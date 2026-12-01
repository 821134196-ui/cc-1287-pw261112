"""命令行演示：把需求中的每个能力串成一次可观察的端到端运行。

子命令：
  demo       完整剧情：建文件 -> 校验 -> 暂停/恢复 -> 中途改动 -> 区间报告 -> 独立重验
  verify     对已存在的存储目录跑一次校验
  resume     从 checkpoint 恢复任务
  groups     只打印“哪些块共享散列”的元数据规划（不读文件内容）

示例：
    python3 -I cli/pwcli.py demo --root /tmp/pw-demo
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pointwise import (FileStore, HashCache, FacetCache,  # noqa: E402
                       VerificationService, UNCONFIRMED)

BLOCK_SIZE = 1024


def _service(root: str, mode: str) -> tuple[FileStore, VerificationService]:
    store = FileStore(os.path.join(root, "store"), block_size=BLOCK_SIZE)
    facet_budget = 8 * BLOCK_SIZE * BLOCK_SIZE if mode == "facet" else 0
    return store, VerificationService(store,
                                      HashCache(256 * BLOCK_SIZE),
                                      FacetCache(facet_budget))


def _print_result(title: str, result) -> None:
    print(f"\n--- {title} ---")
    print(json.dumps(result.summary(), indent=2, ensure_ascii=False))


def cmd_demo(args: argparse.Namespace) -> None:
    root = os.path.abspath(args.root)
    os.makedirs(root, exist_ok=True)
    state = os.path.join(root, "state")
    store, svc = _service(root, args.mode)
    fid = "demo-file"
    store.create_file(fid)

    # 1) 建文件：8 个块，其中 0/2/4/6 内容相同（可共享散列），其余各自不同
    blocks = []
    for i in range(8):
        fill = (b"S" if i % 2 == 0 else bytes([65 + i])) * BLOCK_SIZE
        blocks.append(fill)
    txn = "init"
    store.begin_write(fid, [(0, len(blocks) * BLOCK_SIZE)], txn)
    for i, data in enumerate(blocks):
        store.write_block(fid, i, data, txn)
    store.commit_write(fid, txn, new_size=sum(map(len, blocks)))
    print("[1] 已创建文件，8 个块；偶数块内容相同。"
          "写入提交时摘要已进清单（读取少量元数据即可判断共享）")

    # 2) 元数据规划：任何校验之前就能分组，全程不读文件内容
    job = svc.start_job(fid, state)
    groups = job.plan_shared_groups()
    print(f"[2] 校验前的共享分组（纯元数据）: "
          f"{ {str(k): v for k, v in groups.items()} }")

    # 3) 第一轮完整校验：同内容组只实读代表块，其余走 hash-share
    r1 = svc.start_job(fid, state).run()
    _print_result("[3] 首轮校验", r1)

    # 4) 暂停/恢复：用块级回调在处理完第 3 块后确定性暂停
    job3 = svc.start_job(fid, state)

    def pause_after_3(j, index):
        if index == 3:
            j.pause()

    job3.after_block = pause_after_3
    job3.run_async()
    job3.join(5)
    print(f"\n[4] 块 3 处理完后暂停：status={job3.status}, "
          f"已确认块={sorted(job3.verdicts)}, 待办={list(job3.pending)}")
    resumed = svc.resume_job(job3.checkpoint_path)
    r_resume = resumed.run()
    _print_result("[4] 从 checkpoint 恢复并完成（历史无需留在内存）", r_resume)

    # 5) 校验中途改动：另建一个内容全异的文件，确保每个块都实读；
    #    在块 2 的读操作返回后、版本复查前注入覆盖写提交
    fid2 = "mid-file"
    store.create_file(fid2)
    distinct = [bytes([10 + i, 20 + i]) * (BLOCK_SIZE // 2)
                for i in range(6)]
    txn2 = "init2"
    store.begin_write(fid2, [(0, len(distinct) * BLOCK_SIZE)], txn2)
    for i, data in enumerate(distinct):
        store.write_block(fid2, i, data, txn2)
    store.commit_write(fid2, txn2, new_size=sum(map(len, distinct)))

    real_read = store.read_block
    fired = {"done": False}

    def read_then_mutate(file_id, index):
        data = real_read(file_id, index)
        if file_id == fid2 and index == 2 and not fired["done"]:
            fired["done"] = True
            store.begin_write(fid2,
                              [(2 * BLOCK_SIZE, 3 * BLOCK_SIZE)], "mid")
            store.write_block(fid2, 2, b"M" * BLOCK_SIZE, "mid")
            store.commit_write(fid2, "mid")
            print("\n[5] 校验进行中，块 2 在读后、结论登记前被覆盖写提交")
        return data

    store.read_block = read_then_mutate  # type: ignore[method-assign]
    r_mid = svc.start_job(fid2, state).run()
    _print_result("[5] 含中途改动的校验", r_mid)
    bad = [i for i, v in r_mid.verdicts.items() if v.status == UNCONFIRMED]
    print(f"    无法确认的块: {bad}")
    print(f"    无法确认区间: {[i.to_dict() for i in r_mid.unconfirmable]}")

    # 6) 独立重验：只针对失效块，已确认块不产生任何读取
    store.read_block = real_read  # type: ignore[method-assign]
    reads_before = store.physical_reads
    r_re = svc.reverify_failed(fid2, state, r_mid).run()
    _print_result("[6] 独立重验失效部分", r_re)
    print(f"    本轮物理读块数={store.physical_reads - reads_before}（仅失效块）")


def cmd_verify(args: argparse.Namespace) -> None:
    store, svc = _service(os.path.abspath(args.root), args.mode)
    state = os.path.join(os.path.abspath(args.root), "state")
    for fid in store.files():
        _print_result(f"verify {fid}",
                      svc.start_job(fid, state).run())


def cmd_resume(args: argparse.Namespace) -> None:
    root = os.path.abspath(os.path.dirname(args.checkpoint) or ".")
    # root 推断：checkpoint 通常在 <root>/state 下
    parent = os.path.basename(os.path.dirname(args.checkpoint))
    base = os.path.dirname(os.path.dirname(args.checkpoint)) \
        if parent == "state" else root
    _, svc = _service(base, args.mode)
    job = svc.resume_job(os.path.abspath(args.checkpoint))
    _print_result("resume", job.run())


def cmd_groups(args: argparse.Namespace) -> None:
    store, svc = _service(os.path.abspath(args.root), args.mode)
    state = os.path.join(os.path.abspath(args.root), "state")
    for fid in store.files():
        job = svc.start_job(fid, state)
        print(fid, {str(k): v for k, v in job.plan_shared_groups().items()})


def main() -> None:
    ap = argparse.ArgumentParser(description="点态文件校验服务 CLI")
    ap.add_argument("--mode", choices=["hash-only", "facet"],
                    default="hash-only")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo")
    p_demo.add_argument("--root", default=tempfile.mkdtemp(prefix="pw-cli-"))
    p_demo.set_defaults(func=cmd_demo)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--root", required=True)
    p_verify.set_defaults(func=cmd_verify)

    p_resume = sub.add_parser("resume")
    p_resume.add_argument("checkpoint")
    p_resume.set_defaults(func=cmd_resume)

    p_groups = sub.add_parser("groups")
    p_groups.add_argument("--root", required=True)
    p_groups.set_defaults(func=cmd_groups)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

"""基准测试：仅缓存散列 vs 缓存文件切面。

三类工作负载（对应需求描述）：
1. small-files : 大量小文件的突发校验；
2. overwrites  : 校验轮次之间穿插覆盖写，观察版本绑定导致的缓存失效成本；
3. burst       : 同一批文件上的并发突发校验请求。

每个场景都用两种缓存配置各跑一遍：
- hash-only : 散列缓存有预算，切面缓存预算为 0；
- facet     : 两类缓存都有预算（切面占用按真实块字节计）。

运行：
    python3 -I bench/benchmark.py
    python3 -I bench/benchmark.py --blocks 200 --rounds 5
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pointwise import (FileStore, HashCache, FacetCache,  # noqa: E402
                       VerificationService, WriteConflict)

BLOCK_SIZE = 1024
# 等值字节预算对比：同样的内存，散列条目（约 128B/条）能容纳的块数远多于
# 切面条目（块字节 + 固定开销）。预算差异由 LRU 淘汰行为真实体现。
EQUAL_BUDGET = 256 * 1024      # 256 KiB：宽裕档
TIGHT_BUDGET = 32 * 1024       # 32 KiB：紧张档，制造 LRU 淘汰


def _new_service(root: str, mode: str,
                 budget: int = EQUAL_BUDGET
                 ) -> tuple[FileStore, VerificationService]:
    store = FileStore(os.path.join(root, "store"), block_size=BLOCK_SIZE)
    if mode == "facet":
        # 两种缓存共享等值总预算：散列给 1/4，切面给 3/4
        return store, VerificationService(
            store, HashCache(budget // 4),
            FacetCache(budget * 3 // 4))
    return store, VerificationService(store,
                                      HashCache(budget),
                                      FacetCache(0))


def _fill(store: FileStore, fid: str, blocks: list[bytes]) -> None:
    txn = f"init-{fid}"
    store.begin_write(fid, [(0, len(blocks) * BLOCK_SIZE)], txn)
    for i, data in enumerate(blocks):
        store.write_block(fid, i, data, txn)
    store.commit_write(fid, txn, new_size=sum(map(len, blocks)))


def _overwrite(store: FileStore, fid: str, index: int, data: bytes) -> None:
    start = index * BLOCK_SIZE
    txn = f"ow-{fid}-{index}-{time.monotonic_ns()}"
    store.begin_write(fid, [(start, start + len(data))], txn)
    store.write_block(fid, index, data, txn)
    store.commit_write(fid, txn)


def _verify_all(svc: VerificationService, files: list[str], state: str):
    results = []
    for fid in files:
        results.append(svc.start_job(fid, state).run())
    return results


# ---------------------------------------------------------------------- #
# 场景 1：小文件 + 突发请求
# ---------------------------------------------------------------------- #
def scenario_small_files(root: str, mode: str, n_files: int,
                         blocks_per_file: int, rounds: int) -> dict:
    store, svc = _new_service(root, mode)
    files = []
    for k in range(n_files):
        fid = f"small-{k}"
        store.create_file(fid)
        # 块内容在文件间有重复，制造共享散列机会
        _fill(store, fid,
              [bytes([(i + k) % 64]) * BLOCK_SIZE
               for i in range(blocks_per_file)])
        files.append(fid)
    state = os.path.join(root, "state")

    # 首轮预热：建立清单摘要与两类缓存
    _verify_all(svc, files, state)

    timings = []
    last = None
    for r in range(rounds):
        # 每轮给每个文件追加一个新块（新版本内容），模拟小文件持续增长。
        # 一半文件写入相同字节，制造跨文件共享；另一半各自不同。
        new_idx = blocks_per_file + r
        for k, fid in enumerate(files):
            pattern = (new_idx % 64) if k % 2 == 0 else ((new_idx + k) % 64)
            _overwrite(store, fid, new_idx,
                       bytes([pattern]) * BLOCK_SIZE)
        t0 = time.perf_counter()
        last = _verify_all(svc, files, state)
        timings.append(time.perf_counter() - t0)
    c = _aggregate(last)
    c["latency_seconds"] = [round(x, 4) for x in timings]
    c["latency_median"] = round(statistics.median(timings), 4)
    return c, svc


# ---------------------------------------------------------------------- #
# 场景 2：覆盖写穿插
# ---------------------------------------------------------------------- #
def scenario_overwrites(root: str, mode: str, n_blocks: int,
                        rounds: int, overwrite_fraction: float,
                        budget: int = EQUAL_BUDGET):
    store, svc = _new_service(root, mode, budget)
    fid = "ow-file"
    store.create_file(fid)
    _fill(store, fid, [bytes([i % 64]) * BLOCK_SIZE
                       for i in range(n_blocks)])
    state = os.path.join(root, "state")

    totals = {"disk_reads": 0, "bytes_read": 0, "hash_share_reuses": 0,
              "facet_hits": 0, "hash_cache_hits": 0,
              "blocks_modified": 0, "blocks_unconfirmed": 0}
    timings = []
    for r in range(rounds):
        # 每轮覆盖一部分块（同长度、不同内容），版本逐个提升
        n_ow = max(1, int(n_blocks * overwrite_fraction))
        for i in range(r * n_ow, r * n_ow + n_ow):
            idx = i % n_blocks
            _overwrite(store, fid, idx,
                       bytes([(idx + r + 7) % 64]) * BLOCK_SIZE)
        t0 = time.perf_counter()
        res = svc.start_job(fid, state).run()
        timings.append(time.perf_counter() - t0)
        for k in totals:
            totals[k] += res.counters.to_dict()[k]
    totals["latency_median"] = round(statistics.median(timings), 4)
    totals["mode"] = mode
    return totals, svc


# ---------------------------------------------------------------------- #
# 场景 3：突发并发请求
# ---------------------------------------------------------------------- #
def scenario_burst(root: str, mode: str, n_files: int,
                   blocks_per_file: int, burst: int) -> dict:
    store, svc = _new_service(root, mode)
    files = []
    for k in range(n_files):
        fid = f"burst-{k}"
        store.create_file(fid)
        _fill(store, fid,
              [bytes([(i * 3 + k) % 64]) * BLOCK_SIZE
               for i in range(blocks_per_file)])
        files.append(fid)
    state = os.path.join(root, "state")
    # 预热：第一轮建立缓存/清单摘要
    _verify_all(svc, files, state)

    errors: list[Exception] = []

    def worker() -> None:
        try:
            _verify_all(svc, files, state)
        except WriteConflict as e:  # 校验不拿写锁，理论上不应出现
            errors.append(e)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(burst)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    wall = time.perf_counter() - t0
    assert not errors, errors

    # 突发后再跑一次取计数（代表稳态单轮成本）
    steady = _verify_all(svc, files, state)
    c = _aggregate(steady)
    c["burst_wall_seconds"] = round(wall, 4)
    c["burst_workers"] = burst
    return c, svc


def _aggregate(results) -> dict:
    agg = {"disk_reads": 0, "bytes_read": 0, "bytes_hashed": 0,
           "hash_share_reuses": 0, "facet_hits": 0, "hash_cache_hits": 0,
           "blocks_ok": 0, "blocks_modified": 0, "blocks_unconfirmed": 0}
    for r in results:
        d = r.counters.to_dict()
        for k in agg:
            agg[k] += d[k]
    return agg


def _row(name: str, c: dict, svc: VerificationService) -> str:
    h, f = svc.hash_cache, svc.facet_cache
    return (f"{name:>22} | reads={c['disk_reads']:>5} "
            f"| bytes_read={c['bytes_read']:>9} "
            f"| hash_reuse={c['hash_share_reuses']:>5} "
            f"| facet_hit={c['facet_hits']:>5} "
            f"| hcache_hit={c['hash_cache_hits']:>5} "
            f"| 占用 散列={h.used:>7}B/{len(h):>4}条 淘汰{h.evictions:>4} "
            f"| 切面={f.used:>7}B/{len(f):>3}条 淘汰{f.evictions:>4}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=12)
    ap.add_argument("--blocks", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--burst", type=int, default=8)
    args = ap.parse_args()

    base = tempfile.mkdtemp(prefix="pw-bench-")
    try:
        for scenario, fn, kwargs in [
            ("小文件突发校验", scenario_small_files,
             dict(n_files=args.files, blocks_per_file=8,
                  rounds=args.rounds)),
            ("覆盖写穿插", scenario_overwrites,
             dict(n_blocks=args.blocks, rounds=args.rounds,
                  overwrite_fraction=0.25)),
            ("并发突发请求", scenario_burst,
             dict(n_files=args.files, blocks_per_file=8,
                  burst=args.burst)),
        ]:
            print(f"\n=== 场景：{scenario}（等值预算 {EQUAL_BUDGET // 1024} KiB）===")
            for mode in ("hash-only", "facet"):
                root = os.path.join(base, scenario.replace(" ", "_"), mode)
                os.makedirs(root, exist_ok=True)
                c, svc = fn(root, mode, **kwargs)
                extra = ""
                if "latency_median" in c:
                    extra = f" | 中位耗时={c['latency_median']}s"
                if "burst_wall_seconds" in c:
                    extra = f" | {c['burst_workers']}并发墙钟={c['burst_wall_seconds']}s"
                print(_row(mode, c, svc) + extra)

        # 紧张预算档：模拟“恢复时预算不够”，观察 LRU 淘汰对两种缓存的冲击
        print(f"\n=== 场景：覆盖写穿插（紧张预算 {TIGHT_BUDGET // 1024} KiB，"
              f"触发淘汰）===")
        for mode in ("hash-only", "facet"):
            root = os.path.join(base, "tight", mode)
            os.makedirs(root, exist_ok=True)
            c, svc = scenario_overwrites(
                root, mode, n_blocks=args.blocks, rounds=args.rounds,
                overwrite_fraction=0.25, budget=TIGHT_BUDGET)
            print(_row(mode, c, svc) +
                  f" | 中位耗时={c['latency_median']}s")
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()

"""校验引擎。

一条校验任务的生命周期::

    job = service.start_job(file_id)
    job.run()                 # 可在别的线程 job.pause()
    service.resume_job(path)  # 也可以换一个进程，从磁盘 checkpoint 恢复

正确性的三道闸：
1. 开始前取清单快照（固定视图），并逐块检查写锁——正在覆盖的范围只能判 UNCONFIRMED；
2. 任何缓存复用都以 ``(文件, 块, 版本)`` 为键，版本跃迁即失配，旧散列/旧切面
   绝不可能绑定到新版本；
3. 读盘+散列之后再查一次当前版本，校验期间被覆盖写的块落入
   CHANGED_MID_VERIFY，不产出任何缓存条目。

暂停时只把很小的元数据（清单快照、结论、待办块号、计数器）写成 checkpoint；
恢复时与当前清单对账，被覆盖过的已确认块自动回到待办集合，因此整份历史无需
常驻内存。
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from .cache import FacetCache, HashCache
from .models import (BlockRecord, FileManifest, UNCONFIRMED, OK, MODIFIED,
                     VerifyCounters, Verdict,
                     WRITE_IN_PROGRESS, CHANGED_MID_VERIFY)
from .store import FileStore

PAUSED = "PAUSED"
COMPLETED = "COMPLETED"
CANCELLED = "CANCELLED"


@dataclass
class Interval:
    """无法确认（或被改动）的字节区间。"""

    start: int
    end: int
    block_range: tuple[int, int]
    reason: str

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end,
                "blocks": list(self.block_range), "reason": self.reason}


@dataclass
class JobResult:
    job_id: str
    file_id: str
    status: str
    verdicts: dict[int, Verdict]
    unconfirmable: list[Interval]
    counters: VerifyCounters
    checkpoint_path: Optional[str] = None

    def summary(self) -> dict:
        return {
            "job_id": self.job_id,
            "file_id": self.file_id,
            "status": self.status,
            "blocks_total": len(self.verdicts),
            "unconfirmable_intervals": [i.to_dict()
                                        for i in self.unconfirmable],
            "counters": self.counters.to_dict(),
        }


class VerifyJob:
    """单个文件的一次（可暂停、可恢复的）校验任务。"""

    def __init__(self, service: "VerificationService", file_id: str,
                 job_id: str, snapshot: FileManifest,
                 pending: deque[int], verdicts: dict[int, Verdict],
                 counters: VerifyCounters, checkpoint_path: str):
        self.service = service
        self.file_id = file_id
        self.job_id = job_id
        self.snapshot = snapshot
        self.pending = pending
        self.verdicts = verdicts
        self.counters = counters
        self.checkpoint_path = checkpoint_path
        self._pause = threading.Event()
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status = PAUSED
        # 可选的每块回调：处理完一个块后调用，便于外部确定性地暂停/注入故障
        self.after_block: Optional[callable] = None

    # ---------------- 生命周期 ---------------- #
    def run_async(self) -> "VerifyJob":
        if self._thread is not None:
            raise RuntimeError("任务已在运行")
        self._pause.clear()
        self._thread = threading.Thread(
            target=self._thread_body, name=f"verify-{self.job_id}",
            daemon=True)
        self._thread.start()
        return self

    def join(self, timeout: Optional[float] = None) -> bool:
        """等待任务结束（完成或暂停）。返回是否已结束。"""
        return self._done.wait(timeout)

    def pause(self) -> None:
        """协作式暂停：在当前块边界落盘并停下。"""
        self._pause.set()

    def cancel(self) -> None:
        self._cancel.set()
        self._pause.set()

    @property
    def status(self) -> str:
        return self._status

    def run(self) -> JobResult:
        """前台同步执行（仍可被另一线程 pause/cancel）。"""
        self._run_loop()
        return self.result()

    def _thread_body(self) -> None:
        try:
            self._run_loop()
        finally:
            self._done.set()

    # ---------------- 主循环 ---------------- #
    def _run_loop(self) -> None:
        # 按清单已登记散列排序待办：同散列的块排在一起，代表块读盘确认后，
        # 其余块走纯元数据背书通道（全程不读内容）。
        self._order_pending_by_digest()
        while self.pending:
            if self._cancel.is_set():
                self._status = CANCELLED
                self._save_checkpoint()
                return
            if self._pause.is_set():
                self._status = PAUSED
                self._save_checkpoint()
                return
            index = self.pending.popleft()
            self._process_block(index)
            if self.after_block is not None:
                self.after_block(self, index)
        self._status = COMPLETED
        self._save_checkpoint()

    def _order_pending_by_digest(self) -> None:
        def rank(i: int) -> tuple[str, int]:
            rec = self.snapshot.blocks.get(i)
            # 分组键必须带上长度：同样的字节摘要、不同长度意味着盘上内容不同，
            # 不能仅凭摘要互相背书
            digest = (f"{rec.length}:{rec.digest}"
                      if rec is not None and rec.digest else "")
            # 空摘要排最前，各自独立处理；其余按摘要聚簇
            return ("0" if not digest else "1" + digest, i)

        self.pending = deque(sorted(self.pending, key=rank))

    def _process_block(self, index: int) -> None:
        store = self.service.store
        hashes = self.service.hash_cache
        facets = self.service.facet_cache
        snap_rec = self.snapshot.blocks.get(index)

        # 闸 1：轮到该块时，它是否正处在覆盖写事务中 / 已经消失
        current_version = store.current_version_of(self.file_id, index)
        if current_version is None:
            self._mark_unconfirmed(index, snap_rec, WRITE_IN_PROGRESS)
            return

        key = (self.file_id, index, current_version)

        # 闸 2（共享通道：纯元数据背书）。清单在写入提交时就登记了
        # (长度, 摘要)；同组代表块已在本任务实读确认，且本块仍停在快照
        # 版本——只凭元数据即可确认，不读盘、不算散列。
        if snap_rec is not None and snap_rec.digest is not None:
            rep_idx = self._representative_of(snap_rec.length,
                                              snap_rec.digest)
            rep = self.verdicts.get(rep_idx)
            if (rep is not None and rep.status == OK
                    and rep.digest == snap_rec.digest
                    and current_version == snap_rec.version):
                hashes.put_digest(key, snap_rec.digest)
                self._confirm(index, current_version, snap_rec.digest,
                              source="hash-share")
                self.counters.hash_share_reuses += 1
                return

        # 取字节并确认，按信任强度排序：
        # 1) 切面缓存命中 -> 免盘读，重算散列与清单摘要比对（能发现损坏）；
        # 2) 散列缓存与清单摘要一致 -> 纯元数据快路（无切面预算时的选择）；
        # 3) 实读盘。
        facet = facets.get_facet(key)
        if facet is not None:
            data, source = facet, "facet"
            self.counters.facet_hits += 1
        else:
            cached = hashes.get_digest(key)
            rec_digest = (store.manifest(self.file_id)
                          .blocks[index].digest)
            if cached is not None and rec_digest == cached:
                self._confirm(index, current_version, cached,
                              source="hash-cache")
                self.counters.hash_cache_hits += 1
                return
            data = store.read_block(self.file_id, index)
            source = "disk"
            self.counters.disk_reads += 1
            self.counters.bytes_read += len(data)

        digest = hashlib.sha256(data).hexdigest()
        self.counters.bytes_hashed += len(data)

        # 闸 3：读完算完之后版本是否跃迁（校验中途被覆盖写）
        re_checked = store.current_version_of(self.file_id, index)
        if re_checked != current_version:
            self._mark_unconfirmed(index, snap_rec, CHANGED_MID_VERIFY)
            return

        rec = store.manifest(self.file_id).blocks[index]
        # 长度闸：对照当前清单记录（覆盖写允许块长变化，不能用任务快照）。
        # 实际字节与元数据不符即短写/截断类损坏。
        if len(data) != rec.length:
            self.verdicts[index] = Verdict(
                index=index, status=MODIFIED, version=current_version,
                digest=digest,
                reason=f"length {len(data)} != metadata {rec.length}",
                source=source)
            self.counters.blocks_modified += 1
            return
        if rec.digest is not None and rec.digest != digest:
            # 盘上内容与已登记散列不符：静默损坏或被旁路篡改
            self.verdicts[index] = Verdict(
                index=index, status=MODIFIED, version=current_version,
                digest=digest,
                reason=f"manifest digest {rec.digest} != computed",
                source=source)
            self.counters.blocks_modified += 1
            return

        # 内容确认，填充版本绑定的两类缓存
        hashes.put_digest(key, digest)
        if source == "disk":
            facets.put_facet(key, data)
        self._confirm(index, current_version, digest, source=source)

    def _confirm(self, index: int, version: int, digest: str,
                 source: str) -> None:
        self.verdicts[index] = Verdict(index=index, status=OK,
                                       version=version, digest=digest,
                                       source=source)
        self.counters.blocks_ok += 1

    def _mark_unconfirmed(self, index: int,
                          snap_rec: Optional[BlockRecord], reason: str) -> None:
        version = snap_rec.version if snap_rec is not None else -1
        self.verdicts[index] = Verdict(index=index, status=UNCONFIRMED,
                                       version=version, reason=reason)
        self.counters.blocks_unconfirmed += 1

    # ---------------- 共享散列：只读元数据的整文件通道 ---------------- #
    def plan_shared_groups(self) -> dict[tuple[int, str], list[int]]:
        """按 (块长度, 已登记散列) 把块分组——回答“哪些块共享散列”，全程不读内容。

        长度参与分组：同摘要不同长度的块盘上字节必然不同，不能互相背书。
        """
        groups: dict[tuple[int, str], list[int]] = {}
        for index, rec in self.snapshot.blocks.items():
            if rec.digest is not None:
                groups.setdefault((rec.length, rec.digest), []).append(index)
        for g in groups.values():
            g.sort()
        return groups

    def _representative_of(self, length: int, digest: str) -> int:
        return self.plan_shared_groups()[(length, digest)][0]

    # ---------------- 区间报告 ---------------- #
    def unconfirmable_intervals(self) -> list[Interval]:
        flagged = sorted(i for i, v in self.verdicts.items()
                         if v.status == UNCONFIRMED)
        out: list[Interval] = []
        if not flagged:
            return out
        run = [flagged[0]]
        for i in flagged[1:]:
            if i == run[-1] + 1:
                run.append(i)
            else:
                out.append(self._make_interval(run))
                run = [i]
        out.append(self._make_interval(run))
        return out

    def _make_interval(self, run: list[int]) -> Interval:
        first, last = run[0], run[-1]
        start, _ = self.snapshot.byte_span(first)
        _, end = self.snapshot.byte_span(last)
        reason = self.verdicts[last].reason or UNCONFIRMED
        return Interval(start=start, end=end,
                        block_range=(first, last), reason=reason)

    def result(self) -> JobResult:
        return JobResult(
            job_id=self.job_id, file_id=self.file_id, status=self._status,
            verdicts=dict(self.verdicts),
            unconfirmable=self.unconfirmable_intervals(),
            counters=self.counters,
            checkpoint_path=self.checkpoint_path)

    # ---------------- checkpoint：暂停/恢复的落盘状态 ---------------- #
    def _save_checkpoint(self) -> None:
        payload = {
            "job_id": self.job_id,
            "file_id": self.file_id,
            "snapshot": {
                "file_id": self.snapshot.file_id,
                "block_size": self.snapshot.block_size,
                "version": self.snapshot.version,
                "size": self.snapshot.size,
                "blocks": [b.to_dict()
                           for _, b in sorted(self.snapshot.blocks.items())],
            },
            "pending": list(self.pending),
            "verdicts": {str(i): v.to_dict()
                         for i, v in self.verdicts.items()},
            "counters": self.counters.to_dict(),
        }
        d = os.path.dirname(self.checkpoint_path) or "."
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=1)
        os.replace(tmp, self.checkpoint_path)


class VerificationService:
    """门面：持有存储与两类缓存，负责创建/恢复/重验任务。"""

    def __init__(self, store: FileStore, hash_cache: HashCache,
                 facet_cache: FacetCache):
        self.store = store
        self.hash_cache = hash_cache
        self.facet_cache = facet_cache

    def start_job(self, file_id: str, state_dir: str,
                  job_id: Optional[str] = None,
                  only_blocks: Optional[list[int]] = None) -> VerifyJob:
        snapshot = self.store.snapshot(file_id)
        if only_blocks is not None:
            ordered = sorted(i for i in only_blocks if i in snapshot.blocks)
        else:
            ordered = sorted(snapshot.blocks)
        jid = job_id or f"job-{file_id}-{snapshot.version}-{os.getpid()}-{id(self)}"
        path = os.path.join(state_dir, f"{jid}.checkpoint.json")
        return VerifyJob(self, file_id, jid, snapshot, deque(ordered),
                         {}, VerifyCounters(), path)

    def resume_job(self, checkpoint_path: str) -> VerifyJob:
        """从磁盘恢复。内存里不需要保留任何历史，状态全部来自 checkpoint。"""
        with open(checkpoint_path) as f:
            payload = json.load(f)
        s = payload["snapshot"]
        snapshot = FileManifest(
            file_id=s["file_id"], block_size=s["block_size"],
            version=s["version"], size=s["size"],
            blocks={b["index"]: BlockRecord(**b) for b in s["blocks"]})

        verdicts = {int(i): Verdict(**v)
                    for i, v in payload["verdicts"].items()}
        counters = VerifyCounters.from_dict(payload["counters"])

        # 与当前清单对账：暂停期间被覆盖写过的已确认块，结论作废、回到待办
        pending = deque(payload["pending"])
        invalidated: list[int] = []
        for index, v in list(verdicts.items()):
            cur = self.store.current_version_of(payload["file_id"], index)
            if cur is None or cur != v.version:
                invalidated.append(index)
                verdicts.pop(index)
        for index in sorted(invalidated, reverse=True):
            pending.appendleft(index)

        return VerifyJob(self, payload["file_id"], payload["job_id"],
                         snapshot, pending, verdicts, counters,
                         os.path.abspath(checkpoint_path))

    def reverify_failed(self, file_id: str, state_dir: str,
                        prior: JobResult) -> VerifyJob:
        """独立重验：只挑出上一轮失效/无法确认的块，取全新快照另起任务。

        已确认的块完全不触碰。
        """
        targets = sorted(i for i, v in prior.verdicts.items()
                         if v.status != OK)
        return self.start_job(file_id, state_dir,
                              job_id=f"{prior.job_id}-reverify",
                              only_blocks=targets)

"""块存储与覆盖写事务。

文件按定长块落在 ``<root>/<file_id>/b<index>``。所有写操作都经过事务：

    begin_write -> 锁定涉及的块元数据（locked_by）
                 -> 逐块写盘
                 -> commit：原子地提升文件版本、刷新块版本并作废旧散列

“正在覆盖写的范围必须绑定到同一个已知版本才可复用”由两点保证：
- 事务进行中，范围内块带锁，校验侧只能判 UNCONFIRMED；
- 提交后块的 version 提升、digest 清空，任何以旧版本为键的缓存（散列/切面）
  都无法再命中这个块，必须重新读盘确认。

同一块上的重叠写事务会抛 WriteConflict，由调用方决定重试还是放弃。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading

from .models import BlockRecord, FileManifest


class WriteConflict(RuntimeError):
    """目标块上已有未提交的覆盖写事务。"""


class FileStore:
    def __init__(self, root: str, block_size: int = 4096):
        self.root = os.path.abspath(root)
        self.block_size = block_size
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.RLock()
        # file_id -> FileManifest（可从磁盘懒加载，因此不要求常驻内存）
        self._manifests: dict[str, FileManifest] = {}
        # (file_id, txn_id) -> 块号列表 / 待提交字节 / 写入时算出的摘要；
        # 事务间严格隔离
        self._pending: dict[tuple[str, str], list[int]] = {}
        self._pending_data: dict[tuple[str, str, int], bytes] = {}
        self._pending_digest: dict[tuple[str, str, int], str] = {}
        # 统计接口：让基准测试能独立核对真实盘读量
        self.physical_reads = 0
        self.physical_bytes = 0

    # ------------------------------------------------------------------ #
    # 清单管理（持久化 + 懒加载，支撑跨进程暂停/恢复）
    # ------------------------------------------------------------------ #
    def _manifest_path(self, file_id: str) -> str:
        return os.path.join(self.root, file_id, "manifest.json")

    def _persist_manifest(self, m: FileManifest) -> None:
        """原子写清单：临时文件 + rename，崩溃后要么是旧版要么是新版。"""
        payload = {
            "file_id": m.file_id,
            "block_size": m.block_size,
            "version": m.version,
            "size": m.size,
            "blocks": [b.to_dict()
                       for _, b in sorted(m.blocks.items())],
        }
        d = os.path.join(self.root, m.file_id)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".manifest.tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, self._manifest_path(m.file_id))

    def _load_manifest(self, file_id: str) -> FileManifest:
        with open(self._manifest_path(file_id)) as f:
            payload = json.load(f)
        # 持久化的锁一定来自崩溃前未完成的事务：启动时全部视为已释放，
        # 对应临时块文件一并回收
        blocks = {}
        for b in payload["blocks"]:
            rec = BlockRecord(**b)
            rec.locked_by = None
            blocks[rec.index] = rec
        d = os.path.join(self.root, file_id)
        if os.path.isdir(d):
            for name in os.listdir(d):
                if ".tmp." in name:
                    try:
                        os.unlink(os.path.join(d, name))
                    except OSError:
                        pass
        return FileManifest(file_id=payload["file_id"],
                            block_size=payload["block_size"],
                            version=payload["version"],
                            size=payload["size"], blocks=blocks)

    def create_file(self, file_id: str) -> FileManifest:
        with self._lock:
            if file_id in self._manifests or \
                    os.path.exists(self._manifest_path(file_id)):
                raise ValueError(f"文件 {file_id!r} 已存在")
            os.makedirs(os.path.join(self.root, file_id), exist_ok=True)
            m = FileManifest(file_id=file_id, block_size=self.block_size,
                             version=0, size=0, blocks={})
            self._manifests[file_id] = m
            self._persist_manifest(m)
            return m

    def manifest(self, file_id: str) -> FileManifest:
        with self._lock:
            if file_id not in self._manifests:
                if not os.path.exists(self._manifest_path(file_id)):
                    raise KeyError(file_id)
                self._manifests[file_id] = self._load_manifest(file_id)
            return self._manifests[file_id]

    def snapshot(self, file_id: str) -> FileManifest:
        """取当前清单的深拷贝，作为一次校验任务的固定视图。"""
        with self._lock:
            m = self.manifest(file_id)
            return FileManifest(
                file_id=m.file_id,
                block_size=m.block_size,
                version=m.version,
                size=m.size,
                blocks={i: BlockRecord(**b.to_dict())
                        for i, b in m.blocks.items()},
            )

    def files(self) -> list[str]:
        with self._lock:
            known = set(self._manifests)
            if os.path.isdir(self.root):
                for name in os.listdir(self.root):
                    if os.path.exists(self._manifest_path(name)):
                        known.add(name)
            return sorted(known)

    # ------------------------------------------------------------------ #
    # 覆盖写事务
    # ------------------------------------------------------------------ #
    def begin_write(self, file_id: str, ranges: list[tuple[int, int]],
                    txn_id: str) -> None:
        """锁定字节区间 ranges（每项为 [start, end)）覆盖到的所有块。"""
        m = self.manifest(file_id)
        touched = self._ranges_to_blocks(m, ranges)
        with self._lock:
            for i in touched:
                b = m.blocks.get(i)
                if b is not None and b.is_locked():
                    raise WriteConflict(
                        f"块 {i} 已被写事务 {b.locked_by!r} 锁定")
            for i in touched:
                if i in m.blocks:
                    m.blocks[i].locked_by = txn_id
                else:
                    m.blocks[i] = BlockRecord(index=i, length=0,
                                             version=m.version,
                                             locked_by=txn_id)

    def write_block(self, file_id: str, index: int, data: bytes,
                    txn_id: str) -> None:
        """在事务内写一个块（临时落盘，提交前对校验侧不可见为有效版本）。"""
        m = self.manifest(file_id)
        with self._lock:
            b = m.blocks.get(index)
            if b is None or b.locked_by != txn_id:
                raise WriteConflict(f"块 {index} 未被事务 {txn_id!r} 锁定")
        path = self._block_path(file_id, index)
        tmp = path + f".tmp.{txn_id}"
        with open(tmp, "wb") as f:
            f.write(data)
        # 写入即算摘要并随事务暂存：提交后清单立刻持有新版本块的内容身份，
        # 校验侧无需读过它也能凭元数据判断共享关系
        self._pending.setdefault((file_id, txn_id), []).append(index)
        self._pending_data[(file_id, txn_id, index)] = data
        self._pending_digest[(file_id, txn_id, index)] = (
            hashlib.sha256(data).hexdigest())

    def commit_write(self, file_id: str, txn_id: str,
                     new_size: int | None = None) -> int:
        """提交事务：提升版本、安装新块、作废旧散列。返回新版本号。"""
        m = self.manifest(file_id)
        with self._lock:
            pending = self._pending.pop((file_id, txn_id), [])
            pending_data = self._pending_data
            pending_digest = self._pending_digest
            new_version = m.version + 1
            for i in pending:
                data = pending_data.pop((file_id, txn_id, i))
                new_digest = pending_digest.pop((file_id, txn_id, i))
                tmp = self._block_path(file_id, i) + f".tmp.{txn_id}"
                os.replace(tmp, self._block_path(file_id, i))
                rec = m.blocks[i]
                rec.length = len(data)
                rec.version = new_version
                rec.digest = new_digest  # 新版本自带内容身份；旧版本键失配
                rec.locked_by = None
            # 同事务中只锁定、未实际写的块也要解锁
            for b in m.blocks.values():
                if b.locked_by == txn_id:
                    b.locked_by = None
            if new_size is not None:
                m.size = new_size
            else:
                m.size = max(
                    m.size,
                    max((self._block_end(m, i) for i in pending), default=0),
                )
            m.version = new_version
            self._persist_manifest(m)
            return new_version

    def abort_write(self, file_id: str, txn_id: str) -> None:
        """回滚事务：删除临时文件、释放锁，清单版本不变。"""
        m = self.manifest(file_id)
        with self._lock:
            getattr(self, "_pending", {}).pop((file_id, txn_id), None)
            pd = self._pending_data
            pdig = self._pending_digest
            for key in [k for k in pd if k[0] == file_id and k[1] == txn_id]:
                pd.pop(key, None)
            for key in [k for k in pdig if k[0] == file_id and k[1] == txn_id]:
                pdig.pop(key, None)
            d = os.path.join(self.root, file_id)
            if os.path.isdir(d):
                for name in os.listdir(d):
                    if name.endswith(f".tmp.{txn_id}"):
                        os.unlink(os.path.join(d, name))
            for b in m.blocks.values():
                if b.locked_by == txn_id:
                    b.locked_by = None
            self._persist_manifest(m)

    # ------------------------------------------------------------------ #
    # 读路径（校验侧）
    # ------------------------------------------------------------------ #
    def read_block(self, file_id: str, index: int) -> bytes:
        path = self._block_path(file_id, index)
        with open(path, "rb") as f:
            data = f.read()
        self.physical_reads += 1
        self.physical_bytes += len(data)
        return data

    def current_version_of(self, file_id: str, index: int) -> int | None:
        """提交点上的块版本；块不存在或处于写锁中返回 None。"""
        with self._lock:
            b = self.manifest(file_id).blocks.get(index)
            if b is None or b.is_locked():
                return None
            return b.version

    def destroy(self, file_id: str) -> None:
        with self._lock:
            self._manifests.pop(file_id, None)
        shutil.rmtree(os.path.join(self.root, file_id), ignore_errors=True)

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _block_path(self, file_id: str, index: int) -> str:
        return os.path.join(self.root, file_id, f"b{index}")

    @staticmethod
    def _block_end(m: FileManifest, index: int) -> int:
        start, _ = m.byte_span(index)
        return start + m.blocks[index].length

    @staticmethod
    def _ranges_to_blocks(m: FileManifest,
                          ranges: list[tuple[int, int]]) -> set[int]:
        out: set[int] = set()
        for start, end in ranges:
            if start < 0 or end <= start:
                raise ValueError(f"非法区间 [{start}, {end})")
            first = start // m.block_size
            last = (end - 1) // m.block_size
            out.update(range(first, last + 1))
        return out

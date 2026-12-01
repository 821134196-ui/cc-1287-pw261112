"""核心数据结构。

块是校验与复用的最小单位。每个块记录始终回答三个问题：
1. 它当前有多长（length）；
2. 它是在哪一次写入版本中落盘的（version）——复用缓存的绑定依据；
3. 它当前内容的散列是什么（digest）——不知道时为 None，由下一次校验补算。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

# 块级结论
OK = "OK"                       # 散列与记录一致
MODIFIED = "MODIFIED"           # 读到的内容与记录散列不符（盘上内容损坏/被旁路篡改）
UNCONFIRMED = "UNCONFIRMED"     # 校验期间该块正处于写入或版本跃迁，无法确认

# 无法确认的原因
WRITE_IN_PROGRESS = "WRITE_IN_PROGRESS"    # 轮到该块时，有未提交的写事务
VERSION_ADVANCED = "VERSION_ADVANCED"      # 快照之后、读到它之前，块已经被覆盖
CHANGED_MID_VERIFY = "CHANGED_MID_VERIFY"  # 读完并算完散列后，版本再次发生变化


@dataclass
class BlockRecord:
    """文件清单中的单个块记录（纯元数据，体量很小）。"""

    index: int
    length: int
    version: int
    digest: Optional[str] = None
    locked_by: Optional[str] = None  # 非空表示有写事务正覆盖该块

    def is_locked(self) -> bool:
        return self.locked_by is not None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FileManifest:
    """单个文件的元数据清单。"""

    file_id: str
    block_size: int
    version: int
    size: int
    blocks: dict[int, BlockRecord] = field(default_factory=dict)

    def block_count(self) -> int:
        return len(self.blocks)

    def byte_span(self, index: int) -> tuple[int, int]:
        """返回块对应的字节区间 [start, end)。"""
        start = index * self.block_size
        return start, min(start + self.block_size, self.size)


@dataclass
class Verdict:
    """单个块的校验结论。"""

    index: int
    status: str
    version: int                       # 作出结论时绑定的版本
    digest: Optional[str] = None
    reason: Optional[str] = None       # UNCONFIRMED/MODIFIED 的原因
    source: Optional[str] = None       # disk / facet / hash-share

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VerifyCounters:
    """一次校验（或一个任务生命周期内）的工作量计数。"""

    disk_reads: int = 0          # 实际发生的块读次数
    bytes_read: int = 0          # 实际从盘上读的字节
    bytes_hashed: int = 0        # 送入散列函数的字节
    hash_share_reuses: int = 0   # 仅凭元数据复用共享散列的次数
    facet_hits: int = 0          # 切面缓存命中、免去盘读的次数
    hash_cache_hits: int = 0     # 散列缓存命中的次数
    blocks_ok: int = 0
    blocks_modified: int = 0
    blocks_unconfirmed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VerifyCounters":
        return cls(**d)

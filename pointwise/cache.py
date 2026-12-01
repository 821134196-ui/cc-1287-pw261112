"""有内存预算的两类缓存。

HashCache（仅缓存散列）：
    键为 ``(文件, 块, 写入版本)``，值为散列；另维护一份反向索引
    ``散列 -> 持有者集合``。于是“哪些块共享同一个散列”只需要读这份元数据，
    完全不必碰文件内容。条目极小，预算紧张时也能缓存很多。

FacetCache（缓存文件切面）：
    缓存整块字节（facet），同样以版本为键的一部分。块一旦被覆盖写、版本提升，
    旧切面的键自然失配，绝不会把旧内容错配到新版本上。命中可免去盘读，
    但条目大小等于块大小，预算消耗远高于散列缓存。

两者都是线程安全的 LRU；预算按字节计，超限即从最久未用端淘汰。
预算为 0 表示禁用该缓存。
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Optional

# 每条散列记录的近似内存占用：键三元组 + 64 字符十六进制摘要 + 反向索引摊销
HASH_ENTRY_COST = 128
# 每条切面记录除字节本身外的固定开销
FACET_ENTRY_COST = 96

CacheKey = tuple[str, int, int]  # (file_id, block_index, version)


class _BoundedLru:
    def __init__(self, budget_bytes: int):
        self.budget = max(0, budget_bytes)
        self.used = 0
        self._data: OrderedDict[CacheKey, object] = OrderedDict()
        self._lock = threading.RLock()
        self.evictions = 0

    def _touch(self, key: CacheKey) -> None:
        self._data.move_to_end(key)

    def _entry_cost(self, value: object) -> int:  # pragma: no cover - 抽象
        raise NotImplementedError

    def _on_evict(self, key: CacheKey, value: object) -> None:
        pass

    def _evict_to_fit(self, incoming: int) -> None:
        while self._data and self.used + incoming > self.budget:
            item = self._data.popitem(last=False)
            key, value = item
            self.used -= self._entry_cost(value)
            self.evictions += 1
            self._on_evict(key, value)

    def put(self, key: CacheKey, value: object) -> bool:
        """写入缓存。预算连单条都放不下时返回 False（调用方据此统计）。"""
        with self._lock:
            if self.budget == 0:
                return False
            cost = self._entry_cost(value)
            if key in self._data:
                old = self._data.pop(key)
                self.used -= self._entry_cost(old)
                self._on_evict(key, old)
            if cost > self.budget:
                return False
            self._evict_to_fit(cost)
            self._data[key] = value
            self.used += cost
            return True

    def get(self, key: CacheKey) -> Optional[object]:
        with self._lock:
            if key not in self._data:
                return None
            self._touch(key)
            return self._data[key]

    def contains(self, key: CacheKey) -> bool:
        with self._lock:
            return key in self._data

    def drop_file(self, file_id: str) -> None:
        with self._lock:
            for key in [k for k in self._data if k[0] == file_id]:
                value = self._data.pop(key)
                self.used -= self._entry_cost(value)
                self._on_evict(key, value)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class HashCache(_BoundedLru):
    """版本绑定的散列缓存，带内容反向索引。"""

    def __init__(self, budget_bytes: int):
        super().__init__(budget_bytes)
        # digest -> 持有该摘要的键集合
        self._reverse: dict[str, set[CacheKey]] = {}

    def _entry_cost(self, value: object) -> int:
        return HASH_ENTRY_COST

    def _on_evict(self, key: CacheKey, value: object) -> None:
        holders = self._reverse.get(value)  # type: ignore[arg-type]
        if holders is not None:
            holders.discard(key)
            if not holders:
                del self._reverse[value]  # type: ignore[arg-type]

    def put_digest(self, key: CacheKey, digest: str) -> bool:
        ok = self.put(key, digest)
        if ok:
            self._reverse.setdefault(digest, set()).add(key)
        return ok

    def get_digest(self, key: CacheKey) -> Optional[str]:
        value = self.get(key)
        return None if value is None else str(value)

    def holders_of(self, digest: str) -> frozenset[CacheKey]:
        """只查元数据：返回当前与该散列绑定的所有（文件, 块, 版本）。"""
        with self._lock:
            return frozenset(self._reverse.get(digest, set()))

    def shared_with(self, key: CacheKey, digest: str) -> list[CacheKey]:
        """除自身外，还有哪些键共享同一散列——元数据判断，不读文件。"""
        return sorted(k for k in self.holders_of(digest) if k != key)

    def drop_file(self, file_id: str) -> None:
        super().drop_file(file_id)


class FacetCache(_BoundedLru):
    """版本绑定的块字节（文件切面）缓存。"""

    def _entry_cost(self, value: object) -> int:
        return FACET_ENTRY_COST + len(value)  # type: ignore[arg-type]

    def put_facet(self, key: CacheKey, data: bytes) -> bool:
        return self.put(key, data)

    def get_facet(self, key: CacheKey) -> Optional[bytes]:
        value = self.get(key)
        return None if value is None else bytes(value)  # type: ignore[arg-type]

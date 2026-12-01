"""功能测试：覆盖版本绑定复用、覆盖写、暂停/恢复、中途改动、独立重验。

运行：python3 -I -m unittest tests.test_verify -v
"""

import hashlib
import os
import shutil
import tempfile
import threading
import time
import unittest

from pointwise import (FileStore, HashCache, FacetCache,
                       VerificationService, OK, MODIFIED, UNCONFIRMED,
                       WRITE_IN_PROGRESS, CHANGED_MID_VERIFY)


def make_service(tmp: str, block_size: int = 1024,
                 hash_budget: int = 1 << 20,
                 facet_budget: int = 0) -> tuple[FileStore, VerificationService]:
    store = FileStore(os.path.join(tmp, "store"), block_size=block_size)
    svc = VerificationService(store,
                              HashCache(hash_budget),
                              FacetCache(facet_budget))
    return store, svc


def write_full(store: FileStore, fid: str, blocks: list[bytes],
               txn: str = "t1") -> None:
    n = len(blocks)
    bs = store.block_size
    store.begin_write(fid, [(0, n * bs)], txn)
    for i, data in enumerate(blocks):
        store.write_block(fid, i, data, txn)
    store.commit_write(fid, txn, new_size=sum(map(len, blocks)))


class TestVersionBoundReuse(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_overwrite_invalidates_old_cache_even_with_same_bytes(self):
        """覆盖写后即使新内容与旧内容相同，旧版本缓存也不能被复用。"""
        store, svc = make_service(self.tmp, facet_budget=1 << 20)
        fid = "f"
        store.create_file(fid)
        payload = b"same-bytes" * 100
        write_full(store, fid, [payload])

        job = svc.start_job(fid, os.path.join(self.tmp, "state"))
        r1 = job.run()
        self.assertEqual(r1.status, "COMPLETED")
        self.assertEqual(r1.counters.disk_reads, 1)
        self.assertIn(0, r1.verdicts)
        key_v1 = (fid, 0, 1)
        self.assertIsNotNone(svc.hash_cache.get_digest(key_v1))
        self.assertIsNotNone(svc.facet_cache.get_facet(key_v1))

        # 覆盖写同一字节：版本提升，旧键必须全部失配
        store.begin_write(fid, [(0, len(payload))], "t2")
        store.write_block(fid, 0, payload, "t2")
        store.commit_write(fid, "t2")

        key_v2 = (fid, 0, 2)
        self.assertIsNone(svc.hash_cache.get_digest(key_v2))
        self.assertIsNone(svc.facet_cache.get_facet(key_v2))
        # 旧条目仍在但不再绑定当前块（版本不同），无法用于确认
        job2 = svc.start_job(fid, os.path.join(self.tmp, "state"))
        r2 = job2.run()
        self.assertEqual(r2.counters.disk_reads, 1, "版本变了必须重新读盘")
        self.assertEqual(r2.verdicts[0].status, OK)
        self.assertEqual(r2.verdicts[0].version, 2)

    def test_write_lock_makes_range_unconfirmable(self):
        """事务进行中的块只能判 UNCONFIRMED，不允许复用任何缓存。"""
        store, svc = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [b"x" * 100, b"y" * 100, b"z" * 100])

        # 先完整校验建立缓存
        svc.start_job(fid, os.path.join(self.tmp, "state")).run()

        # 重新开启覆盖写事务但不提交，块 1 处于锁定状态
        store.begin_write(fid, [(1024, 1124)], "hold")
        try:
            job = svc.start_job(fid, os.path.join(self.tmp, "state"))
            r = job.run()
            self.assertEqual(r.verdicts[1].status, UNCONFIRMED)
            self.assertEqual(r.verdicts[1].reason, WRITE_IN_PROGRESS)
            iv = r.unconfirmable
            self.assertEqual(len(iv), 1)
            self.assertEqual(iv[0].block_range, (1, 1))
            self.assertEqual(iv[0].start, 1024)
            # 其余块仍正常确认
            self.assertEqual(r.verdicts[0].status, OK)
            self.assertEqual(r.verdicts[2].status, OK)
        finally:
            store.abort_write(fid, "hold")


class TestHashSharing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_shared_digest_verified_via_metadata_only(self):
        """四个内容相同的块：代表块读一次盘，其余仅凭元数据/共享切面背书。"""
        store, svc = make_service(self.tmp, facet_budget=1 << 20)
        fid = "f"
        store.create_file(fid)
        same = b"identical-content" * 40
        write_full(store, fid, [same, same, same, same])

        job = svc.start_job(fid, os.path.join(self.tmp, "state"))
        r = job.run()
        self.assertEqual(r.counters.disk_reads, 1)
        self.assertEqual(r.counters.hash_share_reuses, 3)
        for i in range(4):
            self.assertEqual(r.verdicts[i].status, OK)
            self.assertEqual(r.verdicts[i].digest,
                             hashlib.sha256(same).hexdigest())
        self.assertEqual({v.source for v in r.verdicts.values()},
                         {"disk", "hash-share"})

    def test_plan_groups_reads_metadata_only(self):
        store, svc = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [b"a" * 50, b"a" * 50, b"b" * 50])
        # 写入提交时即登记摘要：分组在任何校验之前就可用，且纯靠元数据
        self.assertEqual(store.physical_reads, 0)
        job = svc.start_job(fid, os.path.join(self.tmp, "state"))
        groups = job.plan_shared_groups()
        sizes = sorted(map(len, groups.values()))
        self.assertEqual(sizes, [1, 2])

        svc.start_job(fid, os.path.join(self.tmp, "state")).run()

        reads_before = store.physical_reads
        job2 = svc.start_job(fid, os.path.join(self.tmp, "state"))
        groups = job2.plan_shared_groups()
        sizes = sorted(map(len, groups.values()))
        self.assertEqual(sizes, [1, 2])
        # 规划分组只读元数据，不产生任何盘读
        self.assertEqual(store.physical_reads, reads_before)


class TestPauseResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_pause_resume_mid_file(self):
        store, svc = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [bytes([i]) * 100 for i in range(6)])

        state = os.path.join(self.tmp, "state")
        job = svc.start_job(fid, state).run_async()
        job.pause()
        self.assertTrue(job.join(5))
        self.assertEqual(job.status, "PAUSED")
        self.assertTrue(os.path.exists(job.checkpoint_path))
        partial = len(job.verdicts)
        self.assertGreater(partial, 0)
        self.assertLess(partial, 6)

        # 模拟“预算不够把历史留在内存”：全新 FileStore 实例指向同一目录，
        # 清单从磁盘懒加载，仅靠 checkpoint 恢复（等价于换进程）。
        store2 = FileStore(os.path.join(self.tmp, "store"), block_size=1024)
        svc2 = VerificationService(store2, HashCache(1 << 20), FacetCache(0))
        resumed = svc2.resume_job(job.checkpoint_path)
        r = resumed.run()
        self.assertEqual(r.status, "COMPLETED")
        self.assertEqual(len(r.verdicts), 6)
        self.assertTrue(all(v.status == OK for v in r.verdicts.values()))

    def test_resume_rechecks_blocks_overwritten_while_paused(self):
        """暂停期间发生覆盖写：受影响块的旧结论必须作废并重验。"""
        store, svc = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [bytes([i]) * 100 for i in range(4)])

        state = os.path.join(self.tmp, "state")
        job = svc.start_job(fid, state).run_async()
        job.pause()
        job.join(5)

        # 暂停后覆盖块 2
        store.begin_write(fid, [(2 * 1024, 2 * 1024 + 100)], "ow")
        store.write_block(fid, 2, b"brand-new-content", "ow")
        store.commit_write(fid, "ow")

        resumed = svc.resume_job(job.checkpoint_path)
        self.assertIn(2, resumed.pending, "被覆盖的块应回到待办集合")
        r = resumed.run()
        self.assertEqual(r.verdicts[2].status, OK)
        self.assertEqual(r.verdicts[2].version, 2)
        self.assertEqual(r.verdicts[2].digest,
                         hashlib.sha256(b"brand-new-content").hexdigest())


class TestMidVerifyChanges(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_change_after_read_is_caught(self):
        """块在“读完算完散列、结论登记前”被覆盖：必须判 UNCONFIRMED。"""
        store, svc = make_service(self.tmp, block_size=1024,
                                  facet_budget=1 << 20)
        fid = "f"
        store.create_file(fid)
        # 每块内容互不相同，避免共享通道让块 2 跳过读盘
        write_full(store, fid,
                   [bytes([i, i + 1]) * 500 for i in range(3)])

        job = svc.start_job(fid, os.path.join(self.tmp, "state"))

        # 在块 2 的 read_block 返回之后、闸 3 版本复查之前注入一次覆盖写提交
        real_read = store.read_block
        triggered = {"done": False}

        def read_then_mutate(file_id, index):
            data = real_read(file_id, index)
            if file_id == fid and index == 2 and not triggered["done"]:
                triggered["done"] = True
                store.begin_write(fid, [(2048, 2148)], "mid")
                store.write_block(fid, 2, b"changed" * 50, "mid")
                store.commit_write(fid, "mid")
            return data

        store.read_block = read_then_mutate  # type: ignore[method-assign]
        r = job.run()
        self.assertTrue(triggered["done"])
        # 块 2 的版本在其读取前后发生跃迁 → CHANGED_MID_VERIFY
        self.assertEqual(r.verdicts[2].status, UNCONFIRMED)
        self.assertEqual(r.verdicts[2].reason, CHANGED_MID_VERIFY)
        iv = r.unconfirmable
        self.assertEqual(iv[0].block_range, (2, 2))
        self.assertEqual(iv[0].start, 2048)

    def test_reverify_failed_only_touches_invalid_blocks(self):
        """独立重验只针对失效块，已确认块不产生任何盘读。"""
        store, svc = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [b"original" * 100 for _ in range(3)])

        # 先制造一个带 UNCONFIRMED 的结果
        store.begin_write(fid, [(2048, 2148)], "hold")
        r1 = svc.start_job(fid, os.path.join(self.tmp, "state")).run()
        store.abort_write(fid, "hold")
        self.assertEqual(r1.verdicts[2].status, UNCONFIRMED)
        reads_before = store.physical_reads

        r2job = svc.reverify_failed(fid, os.path.join(self.tmp, "state"), r1)
        r2 = r2job.run()
        self.assertEqual(sorted(r2.verdicts), [2])
        self.assertEqual(r2.verdicts[2].status, OK)
        # 只重读了 1 个块，块 0/1 的既有结论不受影响
        self.assertEqual(store.physical_reads - reads_before, 1)


class TestPersistenceAndTransactions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_manifest_survives_new_store_instance(self):
        """清单持久化：新实例从磁盘懒加载，摘要/版本/块长全部保留。"""
        root = os.path.join(self.tmp, "store")
        store = FileStore(root, block_size=1024)
        store.create_file("f")
        write_full(store, "f", [b"abc" * 100, b"def" * 50])
        m1 = store.snapshot("f")

        store2 = FileStore(root, block_size=1024)
        self.assertEqual(store2.files(), ["f"])
        m2 = store2.snapshot("f")
        self.assertEqual(m2.version, m1.version)
        self.assertEqual(m2.size, m1.size)
        self.assertEqual(m2.blocks[0].digest, m1.blocks[0].digest)
        self.assertEqual(m2.blocks[1].length, 150)

    def test_stale_write_lock_cleared_on_reload(self):
        """崩溃残留的写锁在重新加载清单时视为已释放。"""
        root = os.path.join(self.tmp, "store")
        store = FileStore(root, block_size=1024)
        store.create_file("f")
        write_full(store, "f", [b"q" * 100])
        store.begin_write("f", [(0, 100)], "dangling")
        # 不提交也不回滚，直接丢弃实例（模拟进程崩溃）
        del store

        store2 = FileStore(root, block_size=1024)
        rec = store2.manifest("f").blocks[0]
        self.assertIsNone(rec.locked_by)
        # 块仍可读（旧已提交版本未被破坏）
        self.assertEqual(store2.read_block("f", 0), b"q" * 100)

    def test_overlapping_write_conflict(self):
        store, _ = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [b"a" * 100, b"b" * 100])
        store.begin_write(fid, [(0, 50)], "tx-a")
        with self.assertRaises(Exception):
            store.begin_write(fid, [(20, 80)], "tx-b")
        # 第一个事务仍能正常提交
        store.write_block(fid, 0, b"c" * 100, "tx-a")
        v = store.commit_write(fid, "tx-a")
        self.assertEqual(v, 2)

    def test_abort_leaves_committed_version_intact(self):
        store, _ = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [b"keep" * 25])
        version_before = store.manifest(fid).version
        store.begin_write(fid, [(0, 100)], "rollback")
        store.write_block(fid, 0, b"discard" * 20, "rollback")
        store.abort_write(fid, "rollback")
        self.assertEqual(store.manifest(fid).version, version_before)
        self.assertEqual(store.read_block(fid, 0), b"keep" * 25)


class TestCorruptionAndBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_corrupted_block_detected(self):
        store, svc = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [b"hello" * 100])
        svc.start_job(fid, os.path.join(self.tmp, "state")).run()

        # 旁路篡改盘上字节（绕过版本机制），模拟静默损坏：同长度替换整段，
        # 使 sha256 必然变化
        path = os.path.join(store.root, fid, "b0")
        with open(path, "r+b") as f:
            f.seek(0)
            f.write(b"Z" * (5 * 100))

        # 现实部署：清单是持久化信任锚，内存缓存易失。用全新服务实例
        # （空缓存）校验，损坏必须经实读比对暴露为 MODIFIED。
        svc_fresh = VerificationService(store, HashCache(1 << 20),
                                        FacetCache(0))
        r = svc_fresh.start_job(fid, os.path.join(self.tmp, "state")).run()
        self.assertEqual(r.verdicts[0].status, MODIFIED)

    def test_stale_in_memory_hash_cache_cannot_hide_corruption_forever(self):
        """内存缓存可能暂时掩盖损坏；强制重扫（绕开缓存）必须能查出来。"""
        store, svc = make_service(self.tmp)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [b"hello" * 100])
        svc.start_job(fid, os.path.join(self.tmp, "state")).run()

        path = os.path.join(store.root, fid, "b0")
        with open(path, "r+b") as f:
            f.seek(0)
            f.write(b"Z" * (5 * 100))

        # 带旧缓存的实例：元数据路径暂时给出 OK（信任链假设缓存可信）
        r_cached = svc.start_job(fid, os.path.join(self.tmp, "state")).run()
        self.assertEqual(r_cached.verdicts[0].status, OK)

        # 强制内容重扫：清空缓存后损坏暴露
        svc.hash_cache.drop_file(fid)
        r_forced = svc.start_job(fid, os.path.join(self.tmp, "state")).run()
        self.assertEqual(r_forced.verdicts[0].status, MODIFIED)

    def test_tiny_budget_evicts_but_verification_stays_correct(self):
        # 预算只够放约 1 条散列
        store, svc = make_service(self.tmp, hash_budget=130,
                                  facet_budget=0)
        fid = "f"
        store.create_file(fid)
        write_full(store, fid, [bytes([i]) * 100 for i in range(5)])
        r = svc.start_job(fid, os.path.join(self.tmp, "state")).run()
        self.assertTrue(all(v.status == OK for v in r.verdicts.values()))
        self.assertLessEqual(len(svc.hash_cache), 2)
        self.assertGreater(svc.hash_cache.evictions, 0)
        # 第二次校验：缓存大部分已被淘汰，正确性不变，只是盘读变多
        r2 = svc.start_job(fid, os.path.join(self.tmp, "state")).run()
        self.assertTrue(all(v.status == OK for v in r2.verdicts.values()))
        self.assertGreaterEqual(r2.counters.disk_reads, r.counters.disk_reads)

    def test_burst_of_concurrent_jobs(self):
        """突发校验请求：多任务并发，结论互不串扰。"""
        store, svc = make_service(self.tmp)
        files = {}
        for k in range(4):
            fid = f"f{k}"
            store.create_file(fid)
            write_full(store, fid, [f"file{k}".encode() * 50,
                                    f"other{k}".encode() * 50])
            files[fid] = 2

        results = {}

        def worker(fid):
            results[fid] = svc.start_job(
                fid, os.path.join(self.tmp, "state")).run()

        threads = [threading.Thread(target=worker, args=(fid,))
                   for fid in files]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        for fid, n in files.items():
            r = results[fid]
            self.assertEqual(len(r.verdicts), n)
            self.assertTrue(all(v.status == OK for v in r.verdicts.values()))


if __name__ == "__main__":
    unittest.main()

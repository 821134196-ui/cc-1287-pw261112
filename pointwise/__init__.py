"""点态文件校验服务（pointwise file verification service）。

模块划分：
- models:  块记录、清单、校验结论等数据结构
- store:   块存储与覆盖写事务（版本绑定的来源）
- cache:   有预算的散列缓存 / 文件切面缓存
- verify:  校验引擎（暂停/恢复、中途改动检测、独立重验）
- service:面向使用者的门面 API
"""

from .models import (BlockRecord, FileManifest, Verdict, VerifyCounters,
                     OK, MODIFIED, UNCONFIRMED,
                     WRITE_IN_PROGRESS, VERSION_ADVANCED, CHANGED_MID_VERIFY)
from .store import FileStore, WriteConflict
from .cache import HashCache, FacetCache
from .verify import (VerificationService, JobResult, VerifyJob,
                     PAUSED, COMPLETED, CANCELLED)

__all__ = [
    "BlockRecord",
    "FileManifest",
    "Verdict",
    "VerifyCounters",
    "OK",
    "MODIFIED",
    "UNCONFIRMED",
    "WRITE_IN_PROGRESS",
    "VERSION_ADVANCED",
    "CHANGED_MID_VERIFY",
    "FileStore",
    "WriteConflict",
    "HashCache",
    "FacetCache",
    "VerificationService",
    "JobResult",
    "VerifyJob",
    "PAUSED",
    "COMPLETED",
    "CANCELLED",
]

from __future__ import annotations
import time
import threading
import heapq
from dataclasses import dataclass
from typing import Optional, Callable, Dict, Tuple, Any, Union, List
from contextlib import contextmanager
import numpy as np

@dataclass
class CachedFrame:
    frame_id: int
    prev_mv: Union[bytes, np.ndarray]
    prev_yuv: bytes
    curr_yuv: bytes
    insert_ts: float
    deadline: float
    acked_slice: Optional[list] = None
    meta: Optional[dict] = None


class UnackedFrameCache:
    """
    - put(frame_id, mv, yuv): 缓存并设置 100ms 超时
    - ack(frame_id): 收到 ACK 删除（并让对应超时事件失效）
    - 超时：调用 on_loss(frame) 回调（可选），然后删除
    """
    def __init__(
        self,
        timeout_ms: int = 100,
        on_loss: Optional[Callable[[CachedFrame, List[CachedFrame]], None]] = None,
    ):
        self.timeout_sec = timeout_ms / 1000.0
        self.on_loss = on_loss
        self._paused = False
        self._pause_ts = 0.0


        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)

        # frame_id -> CachedFrame
        self._frames: Dict[int, CachedFrame] = {}
        self.repair_buf: Dict[int, CachedFrame] = {}

        # 最小堆：元素是 (deadline, version, frame_id)
        # 用 version 避免 “ACK/更新后旧堆元素仍在” 的问题
        self._heap: list[Tuple[float, int, int]] = []
        self._version: Dict[int, int] = {}  # frame_id -> version

        self._stop = False
        self._worker = threading.Thread(target=self._run, name="UnackedFrameCacheWorker", daemon=True)
        self._worker.start()

    def put(self, frame_id: int, prev_mv: bytes, prev_yuv: bytes, curr_yuv: bytes, meta: Optional[dict] = None) -> None:
        now = time.monotonic()
        deadline = now + self.timeout_sec

        with self._cv:
            # 如果重复 frame_id：覆盖更新（通常不会发生，但做个保护）
            v = self._version.get(frame_id, 0) + 1
            self._version[frame_id] = v

            self._frames[frame_id] = CachedFrame(
                frame_id=frame_id,
                prev_mv=prev_mv,
                prev_yuv=prev_yuv,
                curr_yuv=curr_yuv,
                insert_ts=now,
                deadline=deadline,
                meta=meta,
            )

            self.repair_buf[frame_id] = CachedFrame(
                frame_id=frame_id,
                prev_mv=prev_mv,
                prev_yuv=prev_yuv,
                curr_yuv=curr_yuv,
                insert_ts=now,
                deadline=deadline,
                meta=meta,
            )
            heapq.heappush(self._heap, (deadline, v, frame_id))

            # 唤醒 worker 重新计算最近超时时刻
            self._cv.notify()
    
    def update_mv(self, frame_id: int, new_mv: np.ndarray) -> bool:
        """
        在不影响超时计时器的情况下，更新某一帧的 mv 数据
        返回 True 表示更新成功，False 表示 frame 不存在（已 ACK / 已超时）
        """
        with self._lock:
            frame = self.repair_buf.get(frame_id)
            if frame is None:
                return False
            frame.prev_mv = new_mv
            return True

    def ack(self, frame_id: int) -> bool:
        """收到 ACK：从缓存删除。返回是否命中。"""
        with self._cv:
            frame = self._frames.pop(frame_id, None)
            if frame is None:
                return False
            # version +1 使堆里旧事件全部失效
            self._version[frame_id] = self._version.get(frame_id, 0) + 1
            self._cv.notify()
            return True
    
    def ack_slice(self, frame_id: int, slice_ids: list) -> bool:
        """收到 ACK：从缓存删除。返回是否命中。"""
        with self._cv:
            frame = self._frames.pop(frame_id, None)
            if frame is None:
                return False
            frame.acked_slice = slice_ids.copy()
            trigger_loss = self.on_loss is not None
            self._version[frame_id] = self._version.get(frame_id, 0) + 1
            self._cv.notify()

        if trigger_loss:
            try:
                snapshot = self.snapshot()
                on_loss = self.on_loss
                if on_loss is not None:
                    on_loss(frame, snapshot)
            except Exception:
                pass
        return True

    def get(self, frame_id: int) -> Optional[CachedFrame]:
        with self._lock:
            return self.repair_buf.get(frame_id)

    def snapshot(self) -> List[CachedFrame]:
        """
        返回当前未 ACK 帧的快照（浅拷贝）
        """
        with self._lock:
            return list(self.repair_buf.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._worker.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            with self._cv:
                if self._stop:
                    return
                
                if self._paused:
                    self._cv.wait()
                    continue

                # 清理堆顶的“失效事件”
                self._discard_stale_locked()

                if not self._heap:
                    # 没有待超时帧，睡到有新事件
                    self._cv.wait()
                    continue

                deadline, ver, fid = self._heap[0]
                now = time.monotonic()
                wait_sec = deadline - now

                if wait_sec > 0:
                    # 睡到最近一个 deadline 或被 put/ack 唤醒
                    self._cv.wait(timeout=wait_sec)
                    continue

                # 到点了：弹出并再次校验有效性
                heapq.heappop(self._heap)
                cur_ver = self._version.get(fid, 0)
                if ver != cur_ver:
                    # 旧事件，忽略
                    continue

                frame = self._frames.pop(fid, None)
                # version +1，让未来任何旧事件都失效（防御）
                self._version[fid] = cur_ver + 1

            # 回调放到锁外执行，避免阻塞 put/ack
            if frame is not None and self.on_loss is not None:
                try:
                    snapshot = self.snapshot()   # 👈 获取当前未 ACK 帧快照
                    on_loss = self.on_loss
                    if on_loss is not None:
                        on_loss(frame, snapshot)
                except Exception:
                    # 生产环境建议换成 logging.exception
                    pass


    @contextmanager
    def pause_timer(self):
        self.pause()
        try:
            yield
        finally:
            self.resume()

    def pause(self):
        with self._cv:
            if not self._paused:
                self._paused = True
                self._pause_ts = time.monotonic()

    def resume(self):
        with self._cv:
            if not self._paused:
                return
            now = time.monotonic()
            delta = now - self._pause_ts

            # 🔑 平移所有 deadline
            self._heap = [
                (deadline + delta, ver, fid)
                for (deadline, ver, fid) in self._heap
            ]
            heapq.heapify(self._heap)

            self._paused = False
            self._cv.notify()

    def _discard_stale_locked(self) -> None:
        """丢弃堆顶已失效的事件（必须在锁内调用）"""
        while self._heap:
            deadline, ver, fid = self._heap[0]
            cur_ver = self._version.get(fid, 0)
            if ver != cur_ver:
                heapq.heappop(self._heap)
                continue
            break


import time
import threading
from dataclasses import dataclass
from typing import Optional, Dict, Tuple

@dataclass
class Partial:
    prev_yuv_raw: Optional[bytes] = None
    curr_yuv_raw: Optional[bytes] = None
    mv_raw: Optional[bytes] = None
    ts: float = 0.0
    meta: Optional[dict] = None

class FrameAssembler:
    def __init__(self, cache, max_wait_ms: int = 300):
        self.cache = cache
        self.max_wait_sec = max_wait_ms / 1000.0
        self._lock = threading.RLock()
        self._partial: Dict[int, Partial] = {}

    def put_prev_yuv(self, frame_id: int, prev_yuv_raw: bytes, meta: Optional[dict] = None):
        now = time.monotonic()
        with self._lock:
            p = self._partial.get(frame_id) or Partial(ts=now)
            p.prev_yuv_raw = prev_yuv_raw
            p.ts = p.ts or now
            if meta:
                p.meta = {**(p.meta or {}), **meta}
            self._partial[frame_id] = p
            self._try_commit_locked(frame_id)
    
    def put_curr_yuv(self, frame_id: int, curr_yuv_raw: bytes, meta: Optional[dict] = None):
        now = time.monotonic()
        with self._lock:
            p = self._partial.get(frame_id) or Partial(ts=now)
            p.curr_yuv_raw = curr_yuv_raw
            p.ts = p.ts or now
            if meta:
                p.meta = {**(p.meta or {}), **meta}
            self._partial[frame_id] = p
            self._try_commit_locked(frame_id)

    def put_mv(self, frame_id: int, mv_raw: bytes, meta: Optional[dict] = None):
        now = time.monotonic()
        with self._lock:
            p = self._partial.get(frame_id) or Partial(ts=now)
            p.mv_raw = mv_raw
            p.ts = p.ts or now
            if meta:
                p.meta = {**(p.meta or {}), **meta}
            self._partial[frame_id] = p
            self._try_commit_locked(frame_id)

    def _try_commit_locked(self, frame_id: int):
        p = self._partial.get(frame_id)
        if not p:
            return
        if p.prev_yuv_raw is not None and p.mv_raw is not None and p.curr_yuv_raw is not None:
            # 两者齐了：放进“未 ACK 缓存”（开始 100ms 计时）
            self.cache.put(frame_id=frame_id, prev_mv=p.mv_raw, prev_yuv=p.prev_yuv_raw, curr_yuv=p.curr_yuv_raw, meta=p.meta)
            del self._partial[frame_id]

    def cleanup_stale(self):
        """可选：清理长期只来了一半的数据，避免 partial 泄漏"""
        now = time.monotonic()
        with self._lock:
            dead = [fid for fid, p in self._partial.items() if now - p.ts > self.max_wait_sec]
            for fid in dead:
                del self._partial[fid]

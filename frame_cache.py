"""
frame_cache.py - Frame cache for unacked video frames

Features:
1. Cache units containing frame_index, prev_mv, prev_yuv, curr_yuv, acked_slices, timing info
2. Timeout detection (100ms default) when all required data is provided
3. Loss callback with pause/resume mechanism for other caches during callback execution
4. Smart cleanup: direct removal for oldest acked frames, marking for deferred cleanup for middle frames
"""

from __future__ import annotations
import time
import threading
import heapq
from dataclasses import dataclass, field
from typing import Optional, Callable, Dict, List, Set, Tuple, Union, Any
from contextlib import contextmanager
from enum import Enum
import numpy as np


class FrameState(Enum):
    """State of a cached frame"""
    INCOMPLETE = 0      # Missing required data (prev_yuv, curr_yuv, or prev_mv)
    READY = 1           # All data provided, timer started
    PARTIAL_ACK = 2     # Some slices acked but not complete
    FULL_ACK = 3        # All slices acked (ready for cleanup)
    TIMEOUT = 4         # Timeout triggered, being processed
    MARKED_CLEANUP = 5  # Acked but waiting for older frames to be cleared first


@dataclass
class CachedFrameUnit:
    """
    A single cache unit containing all frame-related data.

    Required data for timer to start:
    - prev_mv: Motion vectors from previous frame
    - prev_yuv: YUV data of previous frame
    - curr_yuv: YUV data of current frame
    """
    frame_index: int                                    # Current frame index
    prev_mv: Optional[Union[bytes, np.ndarray]] = None  # MV from previous frame (pixel units)
    curr_mv: Optional[Union[bytes, np.ndarray]] = None  # MV for current frame (for partial ack recovery)
    prev_yuv: Optional[bytes] = None                    # Previous frame YUV (YUV420p)
    curr_yuv: Optional[bytes] = None                    # Current frame YUV (YUV420p)
    acked_slices: Set[int] = field(default_factory=set) # Slice IDs that have been acked
    meta: Optional[Dict[str, Any]] = None               # Metadata (width, height, etc.)

    # Timing fields
    insert_ts: float = 0.0              # Timestamp when first data arrived
    ready_ts: float = 0.0               # Timestamp when all required data was ready
    deadline: float = 0.0               # Timeout deadline (ready_ts + timeout)

    # State management
    state: FrameState = FrameState.INCOMPLETE
    version: int = 0                    # Version for heap invalidation

    def is_data_ready(self) -> bool:
        """Check if all required data is provided"""
        return (
            self.prev_mv is not None and
            self.curr_mv is not None and
            self.prev_yuv is not None and
            self.curr_yuv is not None
        )

    def is_fully_acked(self, total_slices: Optional[int] = None) -> bool:
        """Check if frame is fully acked"""
        if total_slices is None:
            # If we don't know total slices, check if acked_slices has content
            # and state is FULL_ACK (set externally)
            return self.state == FrameState.FULL_ACK
        return len(self.acked_slices) == total_slices

    def get_missing_data_desc(self) -> str:
        """Get description of missing data"""
        missing = []
        if self.prev_mv is None:
            missing.append("prev_mv")
        if self.curr_mv is None:
            missing.append("curr_mv")
        if self.prev_yuv is None:
            missing.append("prev_yuv")
        if self.curr_yuv is None:
            missing.append("curr_yuv")
        return ", ".join(missing) if missing else "all ready"


class FrameAssembler:
    """
    Assembles frame data from partial inputs.
    Collects prev_yuv, curr_yuv, prev_mv, and curr_mv separately,
    and commits to FrameCache when all data is ready.
    """

    def __init__(self, cache: FrameCache, max_wait_ms: int = 300):
        self.cache = cache
        self.max_wait_sec = max_wait_ms / 1000.0
        self._lock = threading.RLock()
        self._partial: Dict[int, CachedFrameUnit] = {}

    def put_prev_mv(self, frame_index: int, mv_data: Union[bytes, np.ndarray],
                    meta: Optional[Dict[str, Any]] = None) -> None:
        """Put previous frame motion vector data"""
        now = time.monotonic()
        with self._lock:
            unit = self._partial.get(frame_index)
            if unit is None:
                unit = CachedFrameUnit(frame_index=frame_index, insert_ts=now)
            unit.prev_mv = mv_data
            if unit.insert_ts == 0.0:
                unit.insert_ts = now
            if meta:
                unit.meta = {**(unit.meta or {}), **meta}
            self._partial[frame_index] = unit
            self._try_commit(frame_index)

    def put_curr_mv(self, frame_index: int, mv_data: Union[bytes, np.ndarray],
                    meta: Optional[Dict[str, Any]] = None) -> None:
        """Put current frame motion vector data (for partial ack recovery)"""
        now = time.monotonic()
        with self._lock:
            unit = self._partial.get(frame_index)
            if unit is None:
                unit = CachedFrameUnit(frame_index=frame_index, insert_ts=now)
            unit.curr_mv = mv_data
            if unit.insert_ts == 0.0:
                unit.insert_ts = now
            if meta:
                unit.meta = {**(unit.meta or {}), **meta}
            self._partial[frame_index] = unit
            self._try_commit(frame_index)

    def put_prev_yuv(self, frame_index: int, yuv_data: bytes,
                     meta: Optional[Dict[str, Any]] = None) -> None:
        """Put previous frame YUV data"""
        now = time.monotonic()
        with self._lock:
            unit = self._partial.get(frame_index)
            if unit is None:
                unit = CachedFrameUnit(frame_index=frame_index, insert_ts=now)
            unit.prev_yuv = yuv_data
            if unit.insert_ts == 0.0:
                unit.insert_ts = now
            if meta:
                unit.meta = {**(unit.meta or {}), **meta}
            self._partial[frame_index] = unit
            self._try_commit(frame_index)

    def put_curr_yuv(self, frame_index: int, yuv_data: bytes,
                     meta: Optional[Dict[str, Any]] = None) -> None:
        """Put current frame YUV data"""
        now = time.monotonic()
        with self._lock:
            unit = self._partial.get(frame_index)
            if unit is None:
                unit = CachedFrameUnit(frame_index=frame_index, insert_ts=now)
            unit.curr_yuv = yuv_data
            if unit.insert_ts == 0.0:
                unit.insert_ts = now
            if meta:
                unit.meta = {**(unit.meta or {}), **meta}
            self._partial[frame_index] = unit
            self._try_commit(frame_index)

    def _try_commit(self, frame_index: int) -> None:
        """Try to commit frame to cache if all data is ready"""
        unit = self._partial.get(frame_index)
        if unit is None:
            return

        if not unit.is_data_ready():
            print(f"[ASSEMBLER] Frame {frame_index} incomplete: {unit.get_missing_data_desc()}")
            return

        # All data ready, commit to cache
        print(f"[ASSEMBLER] Frame {frame_index} ready, committing to cache")
        self.cache.put_frame(unit)
        del self._partial[frame_index]

    def cleanup_stale(self) -> List[int]:
        """Clean up partial frames that have been waiting too long"""
        now = time.monotonic()
        cleaned = []
        with self._lock:
            stale_ids = [
                fid for fid, unit in self._partial.items()
                if now - unit.insert_ts > self.max_wait_sec
            ]
            for fid in stale_ids:
                del self._partial[fid]
                cleaned.append(fid)
        return cleaned

    def get_pending_frames(self) -> List[int]:
        """Get list of frame indices that are pending (incomplete)"""
        with self._lock:
            return list(self._partial.keys())


class FrameCache:
    """
    Frame cache for managing unacked video frames with timeout detection.

    Key features:
    1. Caches frames that haven't received client ACK
    2. Starts 100ms timer when all required data (prev_mv, curr_mv, prev_yuv, curr_yuv) is provided
    3. Triggers loss callback on timeout, pausing other timers during callback
    4. Smart cleanup based on frame ordering and ACK status
    """

    def __init__(
        self,
        timeout_ms: int = 100,
        on_loss: Optional[Callable[[CachedFrameUnit, List[CachedFrameUnit]], None]] = None,
        total_slices: Optional[int] = None,
    ):
        self.timeout_sec = timeout_ms / 1000.0
        self.on_loss = on_loss
        self.total_slices = total_slices

        # Timer pause state
        self._paused = False
        self._pause_ts: float = 0.0
        self._pause_accumulated: float = 0.0  # Total paused duration

        # Thread synchronization
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)

        # Frame storage
        self._frames: Dict[int, CachedFrameUnit] = {}  # frame_index -> CachedFrameUnit
        self._repair_buf: Dict[int, CachedFrameUnit] = {}  # Persistent buffer for recovery

        # Ordered frame tracking for cleanup logic
        self._frame_order: List[int] = []  # Sorted list of frame indices
        self._acked_order: List[int] = []  # Sorted list of acked frame indices

        # Min heap for timeout: (deadline, version, frame_index)
        self._heap: List[Tuple[float, int, int]] = []
        self._version: Dict[int, int] = {}  # frame_index -> current version

        # Marked frames waiting for cleanup
        self._pending_cleanup: Set[int] = set()  # Frames acked but waiting for older frames

        # Worker thread for timeout detection
        self._stop = False
        self._processing_loss = False  # Flag indicating loss callback is running
        self._worker = threading.Thread(
            target=self._run_timeout_worker,
            name="FrameCacheTimeoutWorker",
            daemon=True
        )
        self._worker.start()

    # ==================== Public API ====================

    def put_frame(self, unit: CachedFrameUnit) -> None:
        """
        Put a complete frame unit into cache.
        Starts the timeout timer immediately since all data should be ready.
        """
        now = time.monotonic()

        with self._cv:
            # Handle duplicate frame_index
            if unit.frame_index in self._frames:
                # Update existing frame
                existing = self._frames[unit.frame_index]
                unit.insert_ts = existing.insert_ts
                unit.acked_slices = existing.acked_slices
                unit.version = existing.version + 1
            else:
                unit.version = 0
                # Track frame order
                self._frame_order.append(unit.frame_index)
                self._frame_order.sort()

            # Set timing info
            unit.ready_ts = now
            unit.deadline = now + self.timeout_sec + self._pause_accumulated
            unit.state = FrameState.READY

            # Store in both buffers
            self._frames[unit.frame_index] = unit
            self._repair_buf[unit.frame_index] = unit
            self._version[unit.frame_index] = unit.version

            # Push to heap
            heapq.heappush(self._heap, (unit.deadline, unit.version, unit.frame_index))

            # Notify worker
            self._cv.notify()

        print(f"[CACHE] Frame {unit.frame_index} added, cache size: {len(self._frames)}, frames: {sorted(self._frames.keys())}")

    def update_mv(self, frame_index: int, new_mv: Union[bytes, np.ndarray]) -> bool:
        """
        Update prev_mv data for a frame without affecting timer.
        Returns True if successful, False if frame not found.
        """
        with self._lock:
            unit = self._repair_buf.get(frame_index)
            if unit is None:
                return False
            unit.prev_mv = new_mv
            return True

    def update_curr_mv(self, frame_index: int, new_mv: Union[bytes, np.ndarray]) -> bool:
        """
        Update curr_mv data for a frame without affecting timer.
        Returns True if successful, False if frame not found.
        """
        with self._lock:
            unit = self._repair_buf.get(frame_index)
            if unit is None:
                return False
            unit.curr_mv = new_mv
            return True

    def ack_frame(self, frame_index: int, is_complete: bool = True,
                  slice_ids: Optional[List[int]] = None) -> bool:
        """
        Handle ACK for a frame.

        Args:
            frame_index: The frame being acked
            is_complete: True if entire frame is acked
            slice_ids: List of acked slice IDs (for partial ACK)

        Returns:
            True if frame was found and updated, False otherwise
        """
        with self._cv:
            unit = self._frames.get(frame_index)
            if unit is None:
                return False

            if is_complete:
                # Full ACK
                unit.state = FrameState.FULL_ACK
                unit.acked_slices.clear()  # Clear to indicate full ack

                # Track in acked order
                if frame_index not in self._acked_order:
                    self._acked_order.append(frame_index)
                    self._acked_order.sort()

                # Invalidate old heap entries
                unit.version += 1
                self._version[frame_index] = unit.version

                # Try cleanup
                self._try_cleanup(frame_index)
            else:
                # Partial ACK (some slices acked)
                if slice_ids:
                    for sid in slice_ids:
                        unit.acked_slices.add(sid)
                    unit.state = FrameState.PARTIAL_ACK

                # Don't change timer - frame still pending
                # But update version to invalidate old heap entries if needed
                unit.version += 1
                self._version[frame_index] = unit.version

            self._cv.notify()
            return True

    def ack_partial_detect_loss(
        self,
        frame_index: int,
        acked_slice_ids: List[int],
        total_slices: int,
        on_loss_callback: Optional[Callable[[CachedFrameUnit, List[CachedFrameUnit]], None]] = None
    ) -> Tuple[bool, List[int]]:
        """
        Handle partial ACK and detect packet loss immediately.

        When we receive a partial ACK, we can determine which slices are lost
        and trigger loss recovery immediately instead of waiting for timeout.

        Args:
            frame_index: The frame being partially acked
            acked_slice_ids: List of slice IDs that were successfully received
            total_slices: Total number of slices in this frame
            on_loss_callback: Optional callback to trigger for loss detection

        Returns:
            (success, lost_slice_ids): Whether frame was found, and list of lost slice IDs
        """
        with self._cv:
            unit = self._frames.get(frame_index)
            if unit is None:
                print(f"[LOSS] Frame {frame_index} not in cache! Cache has: {sorted(self._frames.keys())}")
                return False, []

            # Update acked slices
            for sid in acked_slice_ids:
                unit.acked_slices.add(sid)

            # Calculate lost slices
            all_slices = set(range(total_slices))
            lost_slices = sorted(list(all_slices - unit.acked_slices))
            print(f"[LOSS] Frame {frame_index}: total_slices={total_slices}, acked={sorted(unit.acked_slices)}, lost={lost_slices}")

            unit.state = FrameState.PARTIAL_ACK
            unit.version += 1
            self._version[frame_index] = unit.version

            self._cv.notify()

        # Trigger loss callback if there are lost slices
        if lost_slices and (on_loss_callback or self.on_loss):
            callback = on_loss_callback or self.on_loss
            if callback:
                # Pause other timers during callback
                with self.pause_timer():
                    try:
                        snapshot = self.snapshot()
                        callback(unit, snapshot)
                    except Exception as e:
                        print(f"[LOSS] Error in partial ACK loss callback: {e}")

            # Remove frame after loss callback (frame is processed)
            with self._cv:
                if frame_index in self._frames:
                    self._remove_frame(frame_index)
                    print(f"[LOSS] Frame {frame_index} removed from cache after partial ACK loss processing")

        elif not lost_slices:
            # All slices acked - remove frame from cache (no loss)
            with self._cv:
                if frame_index in self._frames:
                    self._remove_frame(frame_index)
                    print(f"[ACK] Frame {frame_index} fully acked via partial ACK, removed from cache")

        return True, lost_slices

    def trigger_immediate_loss(self, frame_index: int,
                                on_loss_callback: Optional[Callable[[CachedFrameUnit, List[CachedFrameUnit]], None]] = None) -> bool:
        """
        Immediately trigger loss callback for a frame.
        Use this when we know a frame is lost (e.g., via NACK or other detection).

        Args:
            frame_index: The frame to trigger loss for
            on_loss_callback: Optional callback (uses default if not provided)

        Returns:
            True if frame was found and callback triggered, False otherwise
        """
        with self._cv:
            unit = self._frames.get(frame_index)
            if unit is None:
                return False

            # Mark as timeout state
            unit.state = FrameState.TIMEOUT
            unit.version += 1
            self._version[frame_index] = unit.version

            # Remove from active frames
            self._remove_frame(frame_index)

        # Trigger callback outside lock
        callback = on_loss_callback or self.on_loss
        if callback:
            with self.pause_timer():
                try:
                    snapshot = self.snapshot()
                    callback(unit, snapshot)
                except Exception as e:
                    print(f"[LOSS] Error in immediate loss trigger: {e}")

        return True

    def get_frame(self, frame_index: int) -> Optional[CachedFrameUnit]:
        """Get a cached frame unit (from repair buffer for persistence)"""
        with self._lock:
            return self._repair_buf.get(frame_index)

    def get_frame_for_processing(self, frame_index: int) -> Optional[CachedFrameUnit]:
        """Get a cached frame unit from active cache"""
        with self._lock:
            return self._frames.get(frame_index)

    def snapshot(self) -> List[CachedFrameUnit]:
        """Get snapshot of all active frames (unacked or partial)"""
        with self._lock:
            return [
                unit for unit in self._frames.values()
                if unit.state in (FrameState.READY, FrameState.PARTIAL_ACK)
            ]

    def get_all_frames(self) -> List[CachedFrameUnit]:
        """Get all frames in repair buffer"""
        with self._lock:
            return list(self._repair_buf.values())

    def get_ordered_frames(self) -> List[CachedFrameUnit]:
        """Get frames sorted by frame_index"""
        with self._lock:
            return [self._repair_buf[fid] for fid in self._frame_order
                    if fid in self._repair_buf]

    def get_frames_in_range(self, start_idx: int, end_idx: int) -> List[CachedFrameUnit]:
        """Get frames within a range of frame indices"""
        with self._lock:
            return [
                self._repair_buf[fid] for fid in self._frame_order
                if start_idx <= fid <= end_idx and fid in self._repair_buf
            ]

    def __len__(self) -> int:
        """Number of active frames (unacked)"""
        with self._lock:
            return len([u for u in self._frames.values()
                       if u.state in (FrameState.READY, FrameState.PARTIAL_ACK)])

    def total_cached(self) -> int:
        """Total frames in repair buffer"""
        with self._lock:
            return len(self._repair_buf)

    def close(self) -> None:
        """Shutdown the cache and worker thread"""
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._worker.join(timeout=2.0)

    # ==================== Timer Pause/Resume ====================

    @contextmanager
    def pause_timer(self):
        """Context manager to pause timers during callback"""
        self.pause()
        try:
            yield
        finally:
            self.resume()

    def pause(self) -> None:
        """Pause all timers"""
        with self._cv:
            if self._paused:
                return
            self._paused = True
            self._pause_ts = time.monotonic()
            self._cv.notify()

    def resume(self) -> None:
        """Resume all timers, adjusting deadlines"""
        with self._cv:
            if not self._paused:
                return

            # Calculate pause duration
            now = time.monotonic()
            pause_duration = now - self._pause_ts
            self._pause_accumulated += pause_duration

            # Shift all deadlines by pause duration
            self._heap = [
                (deadline + pause_duration, ver, fid)
                for (deadline, ver, fid) in self._heap
            ]
            heapq.heapify(self._heap)

            # Update frame deadlines
            for unit in self._frames.values():
                if unit.state == FrameState.READY:
                    unit.deadline += pause_duration

            self._paused = False
            self._cv.notify()

    def is_paused(self) -> bool:
        """Check if timers are paused"""
        with self._lock:
            return self._paused

    # ==================== Cleanup Logic ====================

    def _try_cleanup(self, acked_frame_index: int) -> None:
        """
        Attempt to cleanup acked frames based on ordering.

        Rules:
        1. If acked frame is the oldest (lowest index), remove it directly
        2. If acked frame is in middle, mark it and wait for older frames
        3. When oldest is cleared, check marked frames for cascading cleanup
        """
        # Find the oldest unacked frame
        oldest_unacked = None
        for fid in self._frame_order:
            unit = self._frames.get(fid)
            if unit and unit.state in (FrameState.READY, FrameState.PARTIAL_ACK):
                oldest_unacked = fid
                break

        # If no oldest unacked, all frames can be cleaned up
        if oldest_unacked is None:
            self._cleanup_all_acked()
            return

        # If the acked frame is older than oldest_unacked, it can be directly cleaned
        # (This handles cases where frame was already acked before)
        if acked_frame_index < oldest_unacked:
            self._remove_frame(acked_frame_index)
            # Check for cascading cleanup
            self._check_cascading_cleanup()
            return

        # If acked frame is the oldest unacked itself
        if acked_frame_index == oldest_unacked:
            self._remove_frame(acked_frame_index)
            # Check for cascading cleanup
            self._check_cascading_cleanup()
            return

        # Otherwise, acked frame is newer than oldest unacked - mark for deferred cleanup
        self._pending_cleanup.add(acked_frame_index)

    def _check_cascading_cleanup(self) -> None:
        """
        Check if any marked frames can now be cleaned up
        (after their older frames were cleared)
        """
        if not self._pending_cleanup:
            return

        # Find current oldest unacked
        oldest_unacked = None
        for fid in self._frame_order:
            unit = self._frames.get(fid)
            if unit and unit.state in (FrameState.READY, FrameState.PARTIAL_ACK):
                oldest_unacked = fid
                break

        # Clean up marked frames that are older than current oldest_unacked
        to_clean = []
        for fid in self._pending_cleanup:
            if oldest_unacked is None or fid < oldest_unacked:
                to_clean.append(fid)

        for fid in to_clean:
            self._pending_cleanup.discard(fid)
            self._remove_frame(fid)

        # Recursive check - cleaning one frame may unlock another
        if to_clean:
            self._check_cascading_cleanup()

    def _cleanup_all_acked(self) -> None:
        """Clean up all frames that are fully acked"""
        to_remove = []
        for fid in self._frame_order:
            unit = self._frames.get(fid)
            if unit and unit.state == FrameState.FULL_ACK:
                to_remove.append(fid)

        for fid in to_remove:
            self._remove_frame(fid)

    def _remove_frame(self, frame_index: int) -> None:
        """Remove a frame from active cache (keep in repair buffer for recovery)"""
        # Remove from active frames
        if frame_index in self._frames:
            del self._frames[frame_index]

        # Remove from ordering
        if frame_index in self._frame_order:
            self._frame_order.remove(frame_index)

        # Remove from acked order
        if frame_index in self._acked_order:
            self._acked_order.remove(frame_index)

        # Remove from pending cleanup
        self._pending_cleanup.discard(frame_index)

        # Invalidate heap entries
        if frame_index in self._version:
            self._version[frame_index] += 1

    def clear_frame(self, frame_index: int) -> bool:
        """
        Completely clear a frame from both cache and repair buffer.
        Use this when frame is confirmed received by client.
        """
        with self._cv:
            self._remove_frame(frame_index)

            # Also remove from repair buffer
            if frame_index in self._repair_buf:
                del self._repair_buf[frame_index]

            self._cv.notify()
            return True

    def clear_all(self) -> None:
        """Clear all frames from cache"""
        with self._cv:
            self._frames.clear()
            self._repair_buf.clear()
            self._frame_order.clear()
            self._acked_order.clear()
            self._pending_cleanup.clear()
            self._heap.clear()
            self._version.clear()
            self._pause_accumulated = 0.0
            self._cv.notify()

    def clear_frames_before(self, frame_index: int) -> List[int]:
        """Clear all frames with index less than given"""
        cleared = []
        with self._cv:
            to_clear = [fid for fid in self._frame_order if fid < frame_index]
            for fid in to_clear:
                self._remove_frame(fid)
                if fid in self._repair_buf:
                    del self._repair_buf[fid]
                cleared.append(fid)
            self._cv.notify()
        return cleared

    # ==================== Timeout Worker ====================

    def _run_timeout_worker(self) -> None:
        """Worker thread for detecting timeouts"""
        while True:
            with self._cv:
                # Check for stop signal
                if self._stop:
                    return

                # If paused, wait for resume
                if self._paused:
                    self._cv.wait()
                    continue

                # Discard stale heap entries
                self._discard_stale_locked()

                # If no pending timeouts, wait
                if not self._heap:
                    self._cv.wait()
                    continue

                # Check earliest deadline
                deadline, ver, fid = self._heap[0]
                now = time.monotonic()
                wait_sec = deadline - now

                if wait_sec > 0:
                    # Wait until deadline or wake signal
                    self._cv.wait(timeout=wait_sec)
                    continue

                # Timeout reached - pop and validate
                heapq.heappop(self._heap)
                cur_ver = self._version.get(fid, 0)
                if ver != cur_ver:
                    # Stale entry, skip
                    continue

                # Get the frame
                unit = self._frames.get(fid)
                if unit is None or unit.state != FrameState.READY:
                    # Frame not active or already acked, skip
                    continue

                # Mark as timeout
                unit.state = FrameState.TIMEOUT
                unit.version += 1
                self._version[fid] = unit.version

                # Set processing flag and pause other timers
                self._processing_loss = True

            # Execute loss callback outside lock
            if unit is not None and self.on_loss is not None:
                with self.pause_timer():
                    try:
                        snapshot = self.snapshot()
                        self.on_loss(unit, snapshot)
                    except Exception as e:
                        # Log exception in production
                        print(f"[FrameCache] Loss callback error for frame {fid}: {e}")

            # Resume timers after callback
            with self._cv:
                self._processing_loss = False
                # If frame still exists after callback, remove from active cache
                if fid in self._frames and self._frames[fid].state == FrameState.TIMEOUT:
                    self._remove_frame(fid)

    def _discard_stale_locked(self) -> None:
        """Discard stale heap entries (must be called with lock)"""
        while self._heap:
            deadline, ver, fid = self._heap[0]
            cur_ver = self._version.get(fid, 0)

            # Check if entry is stale
            if ver != cur_ver:
                heapq.heappop(self._heap)
                continue

            # Check if frame still exists and is in READY state
            unit = self._frames.get(fid)
            if unit is None or unit.state != FrameState.READY:
                heapq.heappop(self._heap)
                continue

            # Valid entry found
            break

    # ==================== Debug/Stats ====================

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self._lock:
            ready_count = len([u for u in self._frames.values()
                              if u.state == FrameState.READY])
            partial_count = len([u for u in self._frames.values()
                                if u.state == FrameState.PARTIAL_ACK])
            full_ack_count = len([u for u in self._frames.values()
                                 if u.state == FrameState.FULL_ACK])

            return {
                "total_frames": len(self._frames),
                "ready_frames": ready_count,
                "partial_ack_frames": partial_count,
                "full_ack_frames": full_ack_count,
                "repair_buffer_size": len(self._repair_buf),
                "pending_cleanup": len(self._pending_cleanup),
                "oldest_frame": self._frame_order[0] if self._frame_order else None,
                "newest_frame": self._frame_order[-1] if self._frame_order else None,
                "paused": self._paused,
                "processing_loss": self._processing_loss,
                "pause_accumulated_ms": self._pause_accumulated * 1000,
            }

    def debug_print(self) -> str:
        """Print debug information"""
        stats = self.get_stats()
        lines = [
            f"FrameCache Stats:",
            f"  Active frames: {stats['total_frames']}",
            f"  Ready (timer running): {stats['ready_frames']}",
            f"  Partial ACK: {stats['partial_ack_frames']}",
            f"  Full ACK: {stats['full_ack_frames']}",
            f"  Repair buffer: {stats['repair_buffer_size']}",
            f"  Pending cleanup: {stats['pending_cleanup']}",
            f"  Frame range: [{stats['oldest_frame']} - {stats['newest_frame']}]",
            f"  Paused: {stats['paused']}",
            f"  Processing loss: {stats['processing_loss']}",
            f"  Pause accumulated: {stats['pause_accumulated_ms']:.1f}ms",
        ]
        return "\n".join(lines)


# ==================== Convenience Factory ====================

def create_frame_cache_with_assembler(
    timeout_ms: int = 100,
    on_loss: Optional[Callable[[CachedFrameUnit, List[CachedFrameUnit]], None]] = None,
    assembler_max_wait_ms: int = 300,
    total_slices: Optional[int] = None,
) -> Tuple[FrameCache, FrameAssembler]:
    """
    Factory function to create a FrameCache with its FrameAssembler.
    """
    cache = FrameCache(
        timeout_ms=timeout_ms,
        on_loss=on_loss,
        total_slices=total_slices,
    )
    assembler = FrameAssembler(cache, max_wait_ms=assembler_max_wait_ms)
    return cache, assembler
"""
error_tracker.py - Global error tracking system for cumulative packet loss errors

Key features:
1. Tracks cumulative errors from packet losses over time
2. Supports error propagation (warping errors forward with MV)
3. Supports partial error clearing when regions are refreshed
4. Commit/confirm/rollback mechanism for refresh operations
5. Thread-safe with proper locking
"""

from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Set, Any, Callable
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ErrorFrame:
    """
    Represents accumulated error at a specific frame index.

    The error is stored in YUV format, tracking differences between
    reconstructed and original frames.
    """
    frame_index: int
    error_y: torch.Tensor  # [H, W] error in Y plane
    error_u: torch.Tensor  # [H, W] error in U plane (upsampled to Y resolution)
    error_v: torch.Tensor  # [H, W] error in V plane (upsampled to Y resolution)
    created_at: float = field(default_factory=time.monotonic)
    last_updated: float = field(default_factory=time.monotonic)

    # Regions that have been refreshed but not yet confirmed
    pending_refresh_regions: Set[int] = field(default_factory=set)  # refresh IDs

    def total_error(self) -> float:
        """Calculate total error magnitude"""
        return (self.error_y.abs().sum() +
                self.error_u.abs().sum() +
                self.error_v.abs().sum()).item()

    def nonzero_count(self) -> int:
        """Count nonzero error pixels"""
        return ((self.error_y != 0).sum() +
                (self.error_u != 0).sum() +
                (self.error_v != 0).sum()).item()


@dataclass
class PendingRefresh:
    """
    Tracks a pending refresh operation that hasn't been ACKed.

    If the refresh frame is lost, we need to rollback the error clearing.
    """
    refresh_id: int
    frame_index: int  # Frame where refresh happened
    region_mask: np.ndarray  # [H, W] bool mask of refreshed region
    saved_error_y: torch.Tensor  # Error that was cleared (for rollback)
    saved_error_u: torch.Tensor
    saved_error_v: torch.Tensor
    created_at: float = field(default_factory=time.monotonic)


class ErrorTracker:
    """
    Global error tracking system for managing cumulative packet loss errors.

    Key concepts:
    1. Error propagation: When new frame loss occurs, warp existing errors forward
    2. Error clearing: When refresh happens, clear error in refreshed regions
    3. Commit/confirm: Refresh is greedy - clear immediately, rollback if lost
    4. History tracking: Maintain error history for debugging and analysis

    Thread-safe implementation with RLock.
    """

    def __init__(
        self,
        device: torch.device = torch.device('cpu'),
        max_history: int = 1000,
        on_error_update: Optional[Callable[[ErrorFrame], None]] = None,
    ):
        self.device = device
        self.max_history = max_history
        self.on_error_update = on_error_update

        self._lock = threading.RLock()

        # Current global error state
        self._current_error: Optional[ErrorFrame] = None
        self._current_frame_index: int = -1

        # Error history: frame_index -> ErrorFrame
        self._error_history: Dict[int, ErrorFrame] = {}

        # Pending refreshes: refresh_id -> PendingRefresh
        # Also indexed by frame_index for quick lookup
        self._pending_refreshes: Dict[int, PendingRefresh] = {}
        self._pending_by_frame: Dict[int, List[int]] = {}  # frame_index -> [refresh_ids]

        # Next refresh ID
        self._next_refresh_id: int = 0

        # Refresh masks applied at each frame (for warp consideration)
        self._refresh_masks: Dict[int, np.ndarray] = {}  # frame_index -> mask

    # ==================== Error Management ====================

    def initialize_error(
        self,
        error_y: torch.Tensor,
        error_u: torch.Tensor,
        error_v: torch.Tensor,
        frame_index: int,
    ) -> ErrorFrame:
        """
        Initialize a new error frame (typically from first loss).
        """
        with self._lock:
            error_frame = ErrorFrame(
                frame_index=frame_index,
                error_y=error_y.to(self.device),
                error_u=error_u.to(self.device),
                error_v=error_v.to(self.device),
            )

            self._current_error = error_frame
            self._current_frame_index = frame_index
            self._error_history[frame_index] = error_frame

            self._trim_history()

            if self.on_error_update:
                self.on_error_update(error_frame)

            return error_frame

    def add_error(
        self,
        error_y: torch.Tensor,
        error_u: torch.Tensor,
        error_v: torch.Tensor,
        frame_index: int,
    ) -> ErrorFrame:
        """
        Add new error to existing cumulative error.

        This is called when a new frame loss occurs.
        """
        with self._lock:
            if self._current_error is None:
                return self.initialize_error(error_y, error_u, error_v, frame_index)

            # If new frame is after current, propagate first
            if frame_index > self._current_frame_index:
                # Note: Propagation should be done externally with MV
                # Here we just update the frame index
                self._current_frame_index = frame_index

            # Accumulate error (clamp to prevent overflow)
            new_y = (self._current_error.error_y + error_y.to(self.device)).clamp(-255, 255)
            new_u = (self._current_error.error_u + error_u.to(self.device)).clamp(-255, 255)
            new_v = (self._current_error.error_v + error_v.to(self.device)).clamp(-255, 255)

            self._current_error.error_y = new_y
            self._current_error.error_u = new_u
            self._current_error.error_v = new_v
            self._current_error.last_updated = time.monotonic()

            # Store in history
            self._error_history[frame_index] = self._current_error
            self._trim_history()

            if self.on_error_update:
                self.on_error_update(self._current_error)

            return self._current_error

    def propagate_error(
        self,
        mv: torch.Tensor,  # [2, H, W] or [2, H/4, W/4] motion vectors
        target_frame_index: int,
        frame_height: int,
        frame_width: int,
    ) -> ErrorFrame:
        """
        Propagate current error forward using motion vectors.

        This is typically called when processing frame N to update
        error from previous frames to frame N.
        """
        with self._lock:
            if self._current_error is None:
                return None

            # Warp error with MV
            # MV is typically at block resolution, upsample to pixel resolution
            if mv.shape[1] != frame_height or mv.shape[2] != frame_width:
                mv_pixel = F.interpolate(
                    mv.unsqueeze(0),
                    size=(frame_height, frame_width),
                    mode='nearest'
                ).squeeze(0)
            else:
                mv_pixel = mv

            warped_y = self._warp_error_plane(self._current_error.error_y, mv_pixel)
            warped_u = self._warp_error_plane(self._current_error.error_u, mv_pixel)
            warped_v = self._warp_error_plane(self._current_error.error_v, mv_pixel)

            # Apply refresh mask if exists for this frame
            if target_frame_index in self._refresh_masks:
                mask = self._refresh_masks[target_frame_index]
                mask_tensor = torch.from_numpy(mask).to(self.device)
                warped_y[mask_tensor] = 0
                warped_u[mask_tensor] = 0
                warped_v[mask_tensor] = 0

            # Update current error
            propagated = ErrorFrame(
                frame_index=target_frame_index,
                error_y=warped_y,
                error_u=warped_u,
                error_v=warped_v,
            )

            self._current_error = propagated
            self._current_frame_index = target_frame_index
            self._error_history[target_frame_index] = propagated
            self._trim_history()

            if self.on_error_update:
                self.on_error_update(propagated)

            return propagated

    def _warp_error_plane(
        self,
        error_plane: torch.Tensor,  # [H, W]
        mv: torch.Tensor,  # [2, H, W]
    ) -> torch.Tensor:
        """
        Warp a single error plane using backward warping with MV.
        """
        H, W = error_plane.shape
        device = error_plane.device

        # Create source coordinates
        # MV indicates displacement from previous to current
        # For backward warping: src = dst - mv
        y_coords = torch.arange(H, device=device).float()
        x_coords = torch.arange(W, device=device).float()
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')

        dx = mv[0]  # horizontal displacement
        dy = mv[1]  # vertical displacement

        src_x = xx - dx
        src_y = yy - dy

        # Normalize to [-1, 1] for grid_sample
        src_x_norm = 2 * src_x / (W - 1) - 1
        src_y_norm = 2 * src_y / (H - 1) - 1

        grid = torch.stack([src_x_norm, src_y_norm], dim=-1).unsqueeze(0)

        # Warp
        warped = F.grid_sample(
            error_plane.unsqueeze(0).unsqueeze(0),
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        ).squeeze(0).squeeze(0)

        return warped

    # ==================== Refresh Management ====================

    def prepare_refresh(
        self,
        frame_index: int,
        region_mask: np.ndarray,  # [H, W] bool mask
    ) -> int:
        """
        Prepare a refresh operation (greedy approach).

        Returns refresh_id for later confirm/rollback.
        The error in masked region is saved for potential rollback.
        """
        with self._lock:
            if self._current_error is None:
                return -1

            refresh_id = self._next_refresh_id
            self._next_refresh_id += 1

            mask_bool = region_mask.astype(bool)

            # Save error in region being refreshed
            saved_y = self._current_error.error_y[mask_bool].clone()
            saved_u = self._current_error.error_u[mask_bool].clone()
            saved_v = self._current_error.error_v[mask_bool].clone()

            pending = PendingRefresh(
                refresh_id=refresh_id,
                frame_index=frame_index,
                region_mask=region_mask.copy(),
                saved_error_y=saved_y,
                saved_error_u=saved_u,
                saved_error_v=saved_v,
            )

            self._pending_refreshes[refresh_id] = pending

            # Index by frame
            if frame_index not in self._pending_by_frame:
                self._pending_by_frame[frame_index] = []
            self._pending_by_frame[frame_index].append(refresh_id)

            # Greedy: clear error immediately
            before_max = self._current_error.error_y.abs().max().item()
            before_mean = self._current_error.error_y.abs().mean().item()

            self._current_error.error_y[mask_bool] = 0
            self._current_error.error_u[mask_bool] = 0
            self._current_error.error_v[mask_bool] = 0

            after_max = self._current_error.error_y.abs().max().item()
            after_mean = self._current_error.error_y.abs().mean().item()

            print(f"[prepare_refresh] Before: max={before_max:.2f}, mean={before_mean:.2f}")
            print(f"[prepare_refresh] After: max={after_max:.2f}, mean={after_mean:.2f}")
            print(f"[prepare_refresh] Current frame index: {self._current_frame_index}, refresh for frame: {frame_index}")

            # Update frame index to match refresh frame
            if frame_index > self._current_frame_index:
                self._current_frame_index = frame_index
                self._current_error.frame_index = frame_index
                print(f"[prepare_refresh] Updated current_frame_index to {frame_index}")

            # Set refresh mask for next frame
            next_frame = frame_index + 1
            self._refresh_masks[next_frame] = region_mask.copy()

            self._current_error.pending_refresh_regions.add(refresh_id)
            self._current_error.last_updated = time.monotonic()

            return refresh_id

    def confirm_refresh(self, refresh_id: int) -> bool:
        """
        Confirm a refresh operation (ACK received).

        Removes pending state, refresh was successful.
        """
        with self._lock:
            pending = self._pending_refreshes.pop(refresh_id, None)
            if pending is None:
                return False

            # Remove from frame index
            frame_idx = pending.frame_index
            if frame_idx in self._pending_by_frame:
                self._pending_by_frame[frame_idx] = [
                    rid for rid in self._pending_by_frame[frame_idx]
                    if rid != refresh_id
                ]
                if not self._pending_by_frame[frame_idx]:
                    del self._pending_by_frame[frame_idx]

            # Remove from pending regions
            if self._current_error is not None:
                self._current_error.pending_refresh_regions.discard(refresh_id)

            return True

    def confirm_refresh_by_frame(self, frame_index: int) -> List[int]:
        """
        Confirm all pending refreshes for a given frame.
        Called when frame receives full ACK.
        """
        with self._lock:
            refresh_ids = self._pending_by_frame.get(frame_index, [])
            confirmed = []
            for rid in refresh_ids:
                if self.confirm_refresh(rid):
                    confirmed.append(rid)
            return confirmed

    def rollback_refresh(self, refresh_id: int) -> bool:
        """
        Rollback a refresh operation (refresh frame was lost).

        Restores the error that was cleared.
        """
        with self._lock:
            pending = self._pending_refreshes.pop(refresh_id, None)
            if pending is None:
                return False

            # Remove refresh mask for next frame
            next_frame = pending.frame_index + 1
            self._refresh_masks.pop(next_frame, None)

            # Restore error in the region
            if self._current_error is not None:
                mask_bool = pending.region_mask.astype(bool)
                # Add back the saved error
                self._current_error.error_y[mask_bool] += pending.saved_error_y
                self._current_error.error_u[mask_bool] += pending.saved_error_u
                self._current_error.error_v[mask_bool] += pending.saved_error_v

                self._current_error.pending_refresh_regions.discard(refresh_id)
                self._current_error.last_updated = time.monotonic()

            # Remove from frame index
            frame_idx = pending.frame_index
            if frame_idx in self._pending_by_frame:
                self._pending_by_frame[frame_idx] = [
                    rid for rid in self._pending_by_frame[frame_idx]
                    if rid != refresh_id
                ]

            return True

    def rollback_refresh_by_frame(self, frame_index: int) -> List[int]:
        """
        Rollback all pending refreshes for a given frame.
        Called when frame timeout/loss occurs.
        """
        with self._lock:
            refresh_ids = self._pending_by_frame.get(frame_index, [])
            rolled_back = []
            for rid in refresh_ids.copy():
                if self.rollback_refresh(rid):
                    rolled_back.append(rid)
            return rolled_back

    def has_pending_refresh(self, frame_index: int) -> bool:
        """Check if there are pending refreshes for a frame"""
        with self._lock:
            return frame_index in self._pending_by_frame and len(self._pending_by_frame[frame_index]) > 0

    def get_pending_refresh_ids(self, frame_index: int) -> List[int]:
        """Get all pending refresh IDs for a frame"""
        with self._lock:
            return list(self._pending_by_frame.get(frame_index, []))

    # ==================== Query Methods ====================

    def get_current_error(self) -> Optional[ErrorFrame]:
        """Get current error state"""
        with self._lock:
            return self._current_error

    def get_error_for_frame(self, frame_index: int) -> Optional[ErrorFrame]:
        """Get error at specific frame"""
        with self._lock:
            return self._error_history.get(frame_index)

    def get_current_frame_index(self) -> int:
        """Get current frame index"""
        with self._lock:
            return self._current_frame_index

    def get_error_yuv(self) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        """Get error as (error_y, error_u, error_v, frame_index)"""
        with self._lock:
            if self._current_error is None:
                return None
            return (
                self._current_error.error_y,
                self._current_error.error_u,
                self._current_error.error_v,
                self._current_frame_index,
            )

    def get_refresh_mask(self, frame_index: int) -> Optional[np.ndarray]:
        """Get refresh mask for a frame"""
        with self._lock:
            return self._refresh_masks.get(frame_index)

    def has_error(self) -> bool:
        """Check if there is any accumulated error"""
        with self._lock:
            return self._current_error is not None and self._current_error.nonzero_count() > 0

    def has_pending_operations(self) -> bool:
        """Check if there are any pending refreshes"""
        with self._lock:
            return len(self._pending_refreshes) > 0

    # ==================== Cleanup Methods ====================

    def clear_error(self) -> None:
        """Clear all error state (e.g., on IDR frame)"""
        with self._lock:
            self._current_error = None
            self._current_frame_index = -1
            self._error_history.clear()
            self._pending_refreshes.clear()
            self._pending_by_frame.clear()
            self._refresh_masks.clear()
            self._next_refresh_id = 0

    def clear_history_before(self, frame_index: int) -> List[int]:
        """Clear error history before given frame"""
        with self._lock:
            to_remove = [fid for fid in self._error_history if fid < frame_index]
            for fid in to_remove:
                del self._error_history[fid]
            return to_remove

    def clear_refresh_masks_after(self, frame_index: int) -> List[int]:
        """Clear refresh masks after given frame"""
        with self._lock:
            to_remove = [fid for fid in self._refresh_masks if fid > frame_index]
            for fid in to_remove:
                del self._refresh_masks[fid]
            return to_remove

    def _trim_history(self) -> None:
        """Trim history to max_history size"""
        with self._lock:
            if len(self._error_history) > self.max_history:
                # Remove oldest entries
                sorted_keys = sorted(self._error_history.keys())
                to_remove = sorted_keys[:len(self._error_history) - self.max_history]
                for fid in to_remove:
                    del self._error_history[fid]

    # ==================== Context Managers ====================

    @contextmanager
    def locked(self):
        """Context manager for locked operations"""
        self._lock.acquire()
        try:
            yield self
        finally:
            self._lock.release()

    def close(self) -> None:
        """Shutdown the error tracker"""
        with self._lock:
            self.clear_error()

    # ==================== Statistics ====================

    def get_stats(self) -> Dict[str, Any]:
        """Get error tracker statistics"""
        with self._lock:
            stats = {
                "has_error": self._current_error is not None,
                "current_frame_index": self._current_frame_index,
                "history_size": len(self._error_history),
                "pending_refreshes": len(self._pending_refreshes),
                "pending_frames": list(self._pending_by_frame.keys()),
                "refresh_masks": list(self._refresh_masks.keys()),
            }

            if self._current_error is not None:
                stats["total_error"] = self._current_error.total_error()
                stats["nonzero_pixels"] = self._current_error.nonzero_count()
                stats["pending_refresh_count"] = len(self._current_error.pending_refresh_regions)

            return stats

    def debug_print(self) -> str:
        """Print debug info"""
        stats = self.get_stats()
        lines = [
            f"ErrorTracker Stats:",
            f"  Has error: {stats['has_error']}",
            f"  Current frame: {stats['current_frame_index']}",
            f"  History size: {stats['history_size']}",
            f"  Pending refreshes: {stats['pending_refreshes']}",
            f"  Pending frames: {stats['pending_frames']}",
            f"  Refresh masks: {stats['refresh_masks']}",
        ]
        if stats['has_error']:
            lines.append(f"  Total error: {stats['total_error']:.1f}")
            lines.append(f"  Nonzero pixels: {stats['nonzero_pixels']}")

        return "\n".join(lines)
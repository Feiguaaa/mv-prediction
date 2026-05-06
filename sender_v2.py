"""
sender_v2.py - Video sender with integrated frame cache and error tracking

Four main components:
1. Frame management - Cache unacked frames, cleanup on ACK/timeout
2. Loss recovery - Neural network prediction for timeout frames
3. Error propagation - Track and propagate cumulative errors
4. Refresh calculation - Compute refresh map based on current error
"""

import os
import time
import struct
import asyncio
import threading
from typing import List, Dict, Optional, Tuple, Any, Set, Union
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Request, Header
from fastapi.responses import Response
import uvicorn

from frame_cache import (
    FrameCache, CachedFrameUnit, FrameAssembler, FrameState
)
from error_tracker import ErrorTracker, ErrorFrame
from jnd_mask import PatchMaskGenerator, _calc_jnd_torch, _patch_mean_torch, to_tensor_4d

torch.cuda.empty_cache()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==================== Model Loading ====================

def load_models():
    """Load MV prediction and refinement models"""
    from models.block_predictor_lite import LightMVPredictor
    from models.mv_refine_dcn import MVRefineNet_DCN

    # Prediction model
    ckpt_pred = '/home/jinxirun/workspace/mv_predictor/Vimeo_Blcok_prediction_200.pth'
    predictor = LightMVPredictor()
    predictor.load_state_dict(torch.load(ckpt_pred, map_location=device), strict=False)
    predictor.to(device)
    predictor.eval()

    # Refinement model
    ckpt_ref = '/home/jinxirun/workspace/mv_predictor/Vimeo_ec_mv_comp_epoch_50.pth'
    refiner = MVRefineNet_DCN()
    refiner.load_state_dict(torch.load(ckpt_ref, map_location=device), strict=False)
    refiner.to(device)

    # Warmup
    dummy = torch.zeros(1, 2, 64, 64).to(device)
    with torch.no_grad():
        _ = predictor(dummy)

    return predictor, refiner


# ==================== Utility Functions ====================

def decode_mv_bytes(mv_data: Union[bytes, np.ndarray], h4: int, w4: int) -> np.ndarray:
    """Decode MV from bytes or numpy array to numpy array [H4, W4, 2]

    Args:
        mv_data: Either raw bytes (int16 array) or numpy array
        h4: Height in blocks
        w4: Width in blocks

    Returns:
        numpy array of shape [h4, w4, 2] with float32 MV values
    """
    if isinstance(mv_data, np.ndarray):
        # Already decoded, check shape and return
        if mv_data.shape == (h4, w4, 2):
            return mv_data.astype(np.float32)
        elif mv_data.shape == (h4 * 4, w4 * 4, 2):
            # Pixel-level, downsample to block-level
            return mv_data[::4, ::4, :].astype(np.float32)
        else:
            # Unexpected shape, try to return as-is
            return mv_data.astype(np.float32)

    # Decode from bytes
    mv_bytes = mv_data
    mv_flat = np.frombuffer(mv_bytes, dtype=np.int16)
    N = w4 * h4
    mvx = mv_flat[:N].reshape((h4, w4))
    mvy = mv_flat[N:2*N].reshape((h4, w4))
    mv = np.stack([mvx, mvy], axis=-1)
    return (mv >> 2).astype(np.float32)


def decode_yuv_bytes(yuv_bytes: bytes, h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode YUV420p bytes to Y, U, V planes"""
    y_size = w * h
    uv_size = (w // 2) * (h // 2)
    y = np.frombuffer(yuv_bytes[:y_size], dtype=np.uint8).reshape((h, w)).copy()
    u = np.frombuffer(yuv_bytes[y_size:y_size+uv_size], dtype=np.uint8).reshape((h//2, w//2)).copy()
    v = np.frombuffer(yuv_bytes[y_size+uv_size:y_size+2*uv_size], dtype=np.uint8).reshape((h//2, w//2)).copy()
    return y, u, v


def mv_to_tensor(mv: np.ndarray) -> torch.Tensor:
    """Convert MV [H, W, 2] to tensor [1, 2, H, W]"""
    return torch.from_numpy(mv.transpose(2, 0, 1)).unsqueeze(0).float().to(device)


def warp_y_with_mv(y_tensor: torch.Tensor, mv_tensor: torch.Tensor) -> torch.Tensor:
    """Warp Y plane using backward warping with MV"""
    H, W = y_tensor.shape
    y_coords = torch.arange(H, device=device).float()
    x_coords = torch.arange(W, device=device).float()
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')

    dx = mv_tensor[0, 0]  # [H, W]
    dy = mv_tensor[0, 1]

    src_x = xx - dx
    src_y = yy - dy

    src_x_norm = 2 * src_x / (W - 1) - 1
    src_y_norm = 2 * src_y / (H - 1) - 1

    grid = torch.stack([src_x_norm, src_y_norm], dim=-1).unsqueeze(0)

    warped = F.grid_sample(
        y_tensor.unsqueeze(0).unsqueeze(0),
        grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True
    ).squeeze(0).squeeze(0)

    return warped


def build_slice_mask(slice_ids: List[int], slice_masks: Dict[int, np.ndarray],
                      h: int, w: int) -> np.ndarray:
    """Build combined mask from acked slice IDs

    Note: slice_masks are stored at MB-level (h/16, w/16).
    This function upsamples them to the requested resolution (h, w).
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    for sid in slice_ids:
        if sid in slice_masks:
            src_mask = slice_masks[sid]  # MB-level (mb_h, mb_w)
            # Upsample MB-level (h/16, w/16) to target resolution (h, w)
            # 1 MB = 4x4 blocks = 16x16 pixels
            # If target is block-level (h/4, w/4), upsample by 4
            # If target is pixel-level (h, w), upsample by 16
            mb_h, mb_w = src_mask.shape
            scale_h = h // mb_h  # 4 for block-level, 16 for pixel-level
            scale_w = w // mb_w
            upsampled = np.repeat(np.repeat(src_mask, scale_h, axis=0), scale_w, axis=1)
            mask |= upsampled
    return mask


# ==================== MVSender V2 ====================

class MVSenderV2:
    """
    Video sender with integrated frame cache and error tracking.

    Manages:
    1. Frame caching with timeout detection
    2. Neural network-based loss recovery
    3. Cumulative error tracking and propagation
    4. Adaptive refresh calculation
    """

    def __init__(self):
        # Load models
        self.predictor, self.refiner = load_models()

        # JND-based mask generator (patch_size=16 for 16x16 blocks)
        self.mask_generator = PatchMaskGenerator(patch_size=16)

        # Slice masks (from encoder)
        self.slice_masks: Dict[int, np.ndarray] = {}
        self.slice_masks_lock = threading.Lock()

        # Error tracker
        self.error_tracker = ErrorTracker(device=device)

        # Frame cache with loss callback
        self.cache = FrameCache(
            timeout_ms=100,
            on_loss=self._on_loss_callback,
            total_slices=None  # Will be set dynamically
        )

        # Frame assembler
        self.assembler = FrameAssembler(self.cache, max_wait_ms=300)

        # Pending refreshes by frame
        self.pending_refreshes: Dict[int, Dict] = {}

        # Current encoding frame index
        self.current_frame_idx: int = 0

        # Refresh in progress flag
        self._refresh_in_progress: bool = False

        # Total slices per frame (from slice_first_mb)
        self.total_slices: int = 0

    # ==================== Part 1: Frame Management ====================

    def put_frame_data(self, frame_idx: int, prev_mv: bytes, curr_mv: bytes,
                       prev_yuv: bytes, curr_yuv: bytes, meta: Dict) -> None:
        """
        Store frame data in cache.
        Called when encoder produces a new frame.
        """
        self.assembler.put_prev_mv(frame_idx, prev_mv, meta)
        self.assembler.put_curr_mv(frame_idx, curr_mv, meta)
        self.assembler.put_prev_yuv(frame_idx, prev_yuv, meta)
        self.assembler.put_curr_yuv(frame_idx, curr_yuv, meta)

    def handle_ack(self, frame_idx: int, is_complete: bool,
                   slice_ids: List[int], is_idr: bool,
                   total_slices: Optional[int] = None) -> None:
        """
        Handle ACK from client.
        Cleans up frames and confirms refreshes.

        For partial ACKs, immediately detect lost slices and trigger recovery.
        """
        if is_idr:
            # IDR frame - clear all state
            self._clear_all_state()
            return

        if is_complete:
            # Full ACK - remove from cache and confirm refresh
            self.cache.ack_frame(frame_idx, is_complete=True)

            # Confirm any pending refresh for this frame
            confirmed = self.error_tracker.confirm_refresh_by_frame(frame_idx)
            for rid in confirmed:
                self.pending_refreshes.pop(frame_idx, None)
            print(f"[ACK] Frame {frame_idx} fully acked, cache size: {len(self.cache)}")
        else:
            # Partial ACK - detect packet loss immediately
            # Use provided total_slices or self.total_slices
            n_total = total_slices if total_slices is not None else self.total_slices

            if n_total > 0:
                # Debug: show total_slices value
                print(f"[ACK] Frame {frame_idx} partial ACK: total_slices={n_total}, acked={slice_ids}")

                # Use new method to detect lost slices and trigger recovery
                success, lost_slices = self.cache.ack_partial_detect_loss(
                    frame_idx, slice_ids, n_total,
                    on_loss_callback=self._on_loss_callback
                )

                if lost_slices:
                    print(f"[LOSS] Frame {frame_idx} detected lost slices: {lost_slices}")
                else:
                    print(f"[ACK] Frame {frame_idx} all slices received (no loss)")
            else:
                # Unknown total slices - just store and wait for timeout
                self.cache.ack_frame(frame_idx, is_complete=False, slice_ids=slice_ids)
                print(f"[ACK] Frame {frame_idx} partial ACK (unknown total): slices={slice_ids}")

        # Cleanup old frames
        self._cleanup_old_frames()

    def _cleanup_old_frames(self) -> None:
        """Remove frames that are fully acked and oldest"""
        # FrameCache handles this internally with smart cleanup logic
        pass

    def _clear_all_state(self) -> None:
        """Clear all state (on IDR or periodic reset)"""
        self.cache.clear_all()
        self.error_tracker.clear_error()
        self.pending_refreshes.clear()
        self._refresh_in_progress = False

    # ==================== Part 2: Loss Recovery ====================

    def _on_loss_callback(self, lost_frame: CachedFrameUnit,
                           snapshot: List[CachedFrameUnit]) -> None:
        """
        Callback when frame timeout detected.
        Performs neural network recovery and error calculation.
        """
        frame_idx = lost_frame.frame_index
        h = lost_frame.meta.get('h', 256)
        w = lost_frame.meta.get('w', 448)
        h4 = h // 4
        w4 = w // 4

        print(f"[LOSS] Frame {frame_idx} timeout, recovering...")

        # Rollback any pending refresh for this frame
        rolled_back = self.error_tracker.rollback_refresh_by_frame(frame_idx)
        if rolled_back:
            print(f"[LOSS] Rolled back {len(rolled_back)} pending refreshes")

        # Check if partial ACK received
        has_partial_ack = len(lost_frame.acked_slices) > 0

        # Decode data
        prev_mv = decode_mv_bytes(lost_frame.prev_mv, h4, w4)  # block-level [h4, w4, 2]
        prev_y, prev_u, prev_v = decode_yuv_bytes(lost_frame.prev_yuv, h, w)
        curr_y, curr_u, curr_v = decode_yuv_bytes(lost_frame.curr_yuv, h, w)

        # Upsample prev_mv to pixel-level for predictor input
        prev_mv_pixel = np.repeat(np.repeat(prev_mv, 4, axis=0), 4, axis=1)  # [h, w, 2]

        # Get current error (propagated to this frame)
        error_yuv = self.error_tracker.get_error_yuv()

        # Add accumulated error to prev_y for recovery reference
        if error_yuv is not None:
            error_y, _, _, error_frame_idx = error_yuv
            if error_frame_idx < frame_idx - 1:
                # Need to propagate error to frame_idx - 1
                # (This should have been done during get_refresh_map)
                pass
            # Add error to prev_y (error is the difference)
            prev_y_with_error = prev_y.astype(np.float32) + error_y.cpu().numpy()
            prev_y_with_error = np.clip(prev_y_with_error, 0, 255).astype(np.uint8)
        else:
            prev_y_with_error = prev_y

        # Run prediction model (pixel-level input/output)
        prev_mv_tensor = mv_to_tensor(prev_mv_pixel)  # [1, 2, h, w]
        with torch.no_grad():
            pred_mv = self.predictor(prev_mv_tensor)  # [1, 2, h, w] output
        pred_mv_np = pred_mv[0].round().cpu().numpy().transpose(1, 2, 0)  # [h, w, 2]

        if has_partial_ack:
            # Build mask from acked slices (block-level)
            with self.slice_masks_lock:
                slice_mask = build_slice_mask(
                    list(lost_frame.acked_slices), self.slice_masks, h4, w4
                )
            print(f"[LOSS] slice_mask shape: {slice_mask.shape}")  # Debug

            # Upsample mask to pixel-level
            mask_pixel = np.repeat(np.repeat(slice_mask, 4, axis=0), 4, axis=1)  # [h, w]
            print(f"[LOSS] mask_pixel shape: {mask_pixel.shape}")  # Debug
            mask_tensor = torch.from_numpy(mask_pixel).float().to(device)
            mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, h, w]
            print(f"[LOSS] mask_tensor shape: {mask_tensor.shape}")  # Debug

            # Get current frame MV for acked regions, upsample to pixel-level
            curr_mv = decode_mv_bytes(lost_frame.curr_mv, h4, w4)  # [h4, w4, 2]
            print(f"[LOSS] curr_mv shape: {curr_mv.shape}")  # Debug
            curr_mv_pixel = np.repeat(np.repeat(curr_mv, 4, axis=0), 4, axis=1)  # [h, w, 2]
            print(f"[LOSS] curr_mv_pixel shape: {curr_mv_pixel.shape}")  # Debug
            curr_mv_tensor = mv_to_tensor(curr_mv_pixel)  # [1, 2, h, w]
            print(f"[LOSS] curr_mv_tensor shape: {curr_mv_tensor.shape}")  # Debug

            # Combine: acked regions use curr_mv, lost regions use pred_mv (both pixel-level)
            print(f"[LOSS] pred_mv shape: {pred_mv.shape}")  # Debug
            combined_mv = curr_mv_tensor * mask_tensor + pred_mv * (1 - mask_tensor)
            print(f"[LOSS] combined_mv shape: {combined_mv.shape}")  # Debug

            # Run refinement on combined MV (pixel-level)
            with torch.no_grad():
                refined_mv, _ = self.refiner(
                    torch.cat([combined_mv, mask_tensor], dim=1)  # [1, 3, h, w]
                )

            # Final MV (pixel-level): refined for lost regions, curr_mv for acked
            final_mv_pixel = refined_mv[0].round().cpu().numpy().transpose(1, 2, 0)  # [h, w, 2]
            final_mv_pixel = final_mv_pixel * (1 - mask_pixel[..., None]) + curr_mv_pixel * mask_pixel[..., None]

            # Downsample to block-level for next frame
            final_mv_block = final_mv_pixel[::4, ::4, :]  # [h4, w4, 2] (take top-left of each block)
            final_mv_np = final_mv_pixel  # pixel-level for warping
            final_mv_for_next = final_mv_block  # block-level for next frame
        else:
            # Full loss - use predicted MV (pixel-level)
            final_mv_np = pred_mv_np  # [h, w, 2]
            # Downsample to block-level for next frame
            final_mv_for_next = pred_mv_np[::4, ::4, :]  # [h4, w4, 2]

        # Warp previous Y to get recovered Y
        prev_y_tensor = torch.from_numpy(prev_y_with_error).float().to(device)
        final_mv_tensor = mv_to_tensor(final_mv_np)
        recovered_y = warp_y_with_mv(prev_y_tensor, final_mv_tensor)
        recovered_y_np = recovered_y.cpu().numpy().clip(0, 255).astype(np.uint8)

        # Update next frame's prev_mv for cascading loss handling (block-level)
        next_frame = self.cache.get_frame(frame_idx + 1)
        if next_frame is not None:
            self.cache.update_mv(frame_idx + 1, final_mv_for_next)

        # ==================== Part 3: Error Calculation ====================

        # Calculate error: original - recovered
        curr_y_float = curr_y.astype(np.float32)
        recovered_y_float = recovered_y_np.astype(np.float32)
        error_y_new = curr_y_float - recovered_y_float  # Can be negative

        # Initialize or add to error tracker
        error_u_new = np.zeros((h, w), dtype=np.float32)
        error_v_new = np.zeros((h, w), dtype=np.float32)

        # If partial ack, mask out the acked regions (they don't have error)
        if has_partial_ack:
            error_y_new[mask_pixel > 0] = 0

        # Add error to tracker
        self.error_tracker.add_error(
            torch.from_numpy(error_y_new),
            torch.from_numpy(error_u_new),
            torch.from_numpy(error_v_new),
            frame_idx
        )

        print(f"[LOSS] Frame {frame_idx} error: {np.abs(error_y_new).sum():.1f}")

        # Propagate error to current encoding frame
        self._propagate_error_to_current_frame(frame_idx)

    # ==================== Part 3: Error Propagation ====================

    def _propagate_error_to_current_frame(self, from_frame_idx: int) -> None:
        """
        Propagate accumulated error from loss frame to current encoding frame.
        Uses MV from cached frames for warping.
        """
        current_idx = self.current_frame_idx
        if from_frame_idx >= current_idx:
            return

        # Get cached frames for MV warping
        frames = self.cache.get_frames_in_range(from_frame_idx, current_idx)

        for frame in frames:
            if frame.frame_index <= from_frame_idx:
                continue

            h = frame.meta.get('h', 256)
            w = frame.meta.get('w', 448)

            # Use prev_mv for warping (backward MV)
            if frame.prev_mv is not None:
                h4 = h // 4
                w4 = w // 4
                prev_mv = decode_mv_bytes(frame.prev_mv, h4, w4)  # [h4, w4, 2]

                # Upsample to pixel-level for error propagation
                prev_mv_pixel = np.repeat(np.repeat(prev_mv, 4, axis=0), 4, axis=1)  # [h, w, 2]
                mv_tensor = torch.from_numpy(prev_mv_pixel.transpose(2, 0, 1)).float().to(device)  # [2, h, w]

                self.error_tracker.propagate_error(mv_tensor, frame.frame_index, h, w)

    def set_current_frame(self, frame_idx: int) -> None:
        """Set current encoding frame index"""
        self.current_frame_idx = frame_idx

    # ==================== Part 4: Refresh Calculation ====================

    def get_refresh_map(self, frame_idx: int, threshold: float = 5.0,
                        curr_y: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Calculate refresh map based on current error using JND model.
        Returns mask of regions that need refresh.

        Process:
        1. Get current error state
        2. Propagate error to this frame if needed
        3. Calculate JND-aware perceptual error
        4. Identify high-error regions using JND masking
        5. Prepare refresh (greedy clear with rollback support)

        Args:
            frame_idx: Current frame index
            threshold: Threshold for perceptual error (default 5.0)
            curr_y: Current Y plane for JND calculation (optional, will try to get from cache)
        """
        import cv2

        # Create debug output directory
        debug_dir = "/home/jinxirun/workspace/mv_predictor/debug_output"
        os.makedirs(debug_dir, exist_ok=True)

        # Propagate error if needed
        current_error_idx = self.error_tracker.get_current_frame_index()
        if current_error_idx < frame_idx - 1:
            self._propagate_error_to_current_frame(current_error_idx)

        # Get error for this frame
        error_yuv = self.error_tracker.get_error_yuv()
        if error_yuv is None:
            print(f"[REFRESH] Frame {frame_idx}: No error tracked")
            return None

        error_y, error_u, error_v, error_frame_idx = error_yuv
        h, w = error_y.shape

        # Save input error as grayscale image
        abs_error_np = error_y.abs().cpu().numpy()
        error_vis = np.clip(abs_error_np, 0, 255).astype(np.uint8)
        cv2.imwrite(f"{debug_dir}/error_input_frame_{frame_idx}.png", error_vis)
        print(f"[DEBUG] Saved error input: {debug_dir}/error_input_frame_{frame_idx}.png")

        # Try to get current Y for JND calculation
        if curr_y is None:
            # Try to get from cache (previous frame's YUV)
            prev_frame = self.cache.get_frame(frame_idx - 1)
            if prev_frame is not None and prev_frame.curr_yuv is not None:
                prev_y, _, _ = decode_yuv_bytes(prev_frame.curr_yuv, h, w)
                curr_y = prev_y

        # Use JND model to calculate perceptual error
        if curr_y is not None:
            # Convert Y to tensor for JND calculation
            y_tensor = torch.from_numpy(curr_y).float().to(device).unsqueeze(0).unsqueeze(0)

            # Calculate JND map
            jnd = _calc_jnd_torch(y_tensor)  # [1, 1, H, W]

            # Save JND map for debugging
            jnd_np = jnd.squeeze().cpu().numpy()
            jnd_vis = np.clip(jnd_np, 0, 255).astype(np.uint8)
            cv2.imwrite(f"{debug_dir}/jnd_map_frame_{frame_idx}.png", jnd_vis)

            # Calculate perceptual error: max(0, |error| - JND)
            abs_error_tensor = error_y.abs().unsqueeze(0).unsqueeze(0)
            perceptual_error = torch.clamp(abs_error_tensor - jnd, min=0.0)

            # Save perceptual error for debugging
            perceptual_error_np = perceptual_error.squeeze().cpu().numpy()
            perceptual_vis = np.clip(perceptual_error_np, 0, 255).astype(np.uint8)
            cv2.imwrite(f"{debug_dir}/perceptual_error_frame_{frame_idx}.png", perceptual_vis)

            # Downsample to patch level (16x16 blocks)
            patch_means = _patch_mean_torch(perceptual_error, patch_size=16)  # [1, 1, H/16, W/16]
            refresh_map = (patch_means > threshold).squeeze().cpu().numpy().astype(np.uint8)

            # Debug output
            perceptual_error_np = perceptual_error.squeeze().cpu().numpy()
            max_perceptual = perceptual_error_np.max()
            mean_perceptual = perceptual_error_np.mean()
            nonzero_perceptual = np.count_nonzero(perceptual_error_np > 0.1)
            blocks_needed = refresh_map.sum()

            print(f"[REFRESH] Frame {frame_idx}: JND model applied")
            print(f"[REFRESH]   perceptual_error: max={max_perceptual:.2f}, mean={mean_perceptual:.2f}, nonzero={nonzero_perceptual}")
            print(f"[REFRESH]   blocks_needed={blocks_needed} (threshold={threshold})")

        else:
            # Fallback: simple threshold without JND
            abs_error = error_y.abs().cpu().numpy()
            max_error = abs_error.max()
            mean_error = abs_error.mean()
            nonzero_count = np.count_nonzero(abs_error > 1)
            print(f"[REFRESH] Frame {frame_idx}: No Y ref, using simple threshold")
            print(f"[REFRESH]   raw_error: max={max_error:.2f}, mean={mean_error:.2f}, nonzero={nonzero_count}")

            # Simple block-level threshold
            block_h, block_w = 16, 16
            refresh_map = np.zeros((h // block_h, w // block_w), dtype=np.uint8)
            for by in range(h // block_h):
                for bx in range(w // block_w):
                    block_error = abs_error[
                        by*block_h:(by+1)*block_h,
                        bx*block_w:(bx+1)*block_w
                    ].mean()
                    if block_error > threshold:
                        refresh_map[by, bx] = 1

            print(f"[REFRESH]   blocks_needed={refresh_map.sum()} (threshold={threshold})")

        # Save refresh_map as binary black/white image
        refresh_map_vis = refresh_map * 255  # 0=black (no refresh), 255=white (need refresh)
        cv2.imwrite(f"{debug_dir}/refresh_map_frame_{frame_idx}.png", refresh_map_vis)
        print(f"[DEBUG] Saved refresh_map: {debug_dir}/refresh_map_frame_{frame_idx}.png")

        # Upsample to pixel resolution for error clearing
        refresh_mask = np.repeat(np.repeat(refresh_map, 16, axis=0), 16, axis=1)
        refresh_mask = refresh_mask[:h, :w]

        # Check if any regions to refresh
        if refresh_mask.sum() == 0:
            print(f"[REFRESH] Frame {frame_idx}: No refresh needed")
            return None

        # Prepare refresh (greedy - clear error immediately)
        refresh_id = self.error_tracker.prepare_refresh(frame_idx, refresh_mask.astype(bool))

        # Verify error was cleared
        error_after = self.error_tracker.get_error_yuv()
        if error_after:
            error_y_after = error_after[0].cpu().numpy()
            max_after = np.abs(error_y_after).max()
            mean_after = np.abs(error_y_after).mean()
            print(f"[REFRESH] Frame {frame_idx}: After prepare_refresh, max={max_after:.2f}, mean={mean_after:.2f}")

        # Store pending refresh for rollback
        self.pending_refreshes[frame_idx] = {
            'refresh_id': refresh_id,
            'mask': refresh_mask,
        }

        print(f"[REFRESH] Frame {frame_idx}: {refresh_mask.sum()} pixels cleared, id={refresh_id}")

        return refresh_map

    def get_current_error_visualization(self) -> Optional[np.ndarray]:
        """Get current error for visualization"""
        error_yuv = self.error_tracker.get_error_yuv()
        if error_yuv is None:
            return None
        error_y, _, _, _ = error_yuv
        return error_y.cpu().numpy()

    # ==================== Slice Mask Management ====================

    def set_slice_masks(self, width: int, height: int, first_mbs: List[int]) -> None:
        """Build slice masks from encoder first_mb addresses"""
        mb_w = width
        mb_h = height
        total_mbs = mb_w * mb_h

        # Save total slices count for loss detection
        self.total_slices = len(first_mbs)

        indexed = list(enumerate(first_mbs))
        indexed.sort(key=lambda x: x[1])

        sorted_slice_ids = [i for i, _ in indexed]
        sorted_first_mbs = [v for _, v in indexed]

        ranges = []
        for i, start in enumerate(sorted_first_mbs):
            end = sorted_first_mbs[i + 1] if i + 1 < len(sorted_first_mbs) else total_mbs
            ranges.append((start, end))

        with self.slice_masks_lock:
            self.slice_masks.clear()
            for order_idx, (start, end) in enumerate(ranges):
                slice_id = sorted_slice_ids[order_idx]
                flat = np.zeros((total_mbs,), dtype=np.uint8)
                flat[start:end] = 1
                mask = flat.reshape((mb_h, mb_w))
                self.slice_masks[slice_id] = mask

        print(f"[CONFIG] Slice masks configured: {self.total_slices} slices for {width}x{height} MB grid")


# ==================== FastAPI Application ====================

app = FastAPI()
sender = MVSenderV2()


@app.post("/infer_mv")
async def infer_mv(
    request: Request,
    width4: int = Header(..., alias="X-Width4"),
    height4: int = Header(..., alias="X-Height4"),
    frame_id: int = Header(..., alias="X-T"),
):
    """
    Receive prev_mv (MV from previous frame) for frame_id+1.
    When encoding frame N, we send its MV which will be the prev_mv for frame N+1.
    """
    raw = await request.body()
    meta = {"w4": width4, "h4": height4, "w": width4 * 4, "h": height4 * 4}
    sender.assembler.put_prev_mv(frame_id + 1, raw, meta=meta)
    sender.assembler.put_curr_mv(frame_id, raw, meta=meta)
    sender.set_current_frame(frame_id)
    return {"status": "MV processed"}


@app.post("/infer_curr_mv")
async def infer_curr_mv(
    request: Request,
    width4: int = Header(..., alias="X-Width4"),
    height4: int = Header(..., alias="X-Height4"),
    frame_id: int = Header(..., alias="X-T"),
):
    """
    Receive curr_mv (MV for current frame) - needed for partial loss recovery.
    When frame N has partial ACK, we need its original MV to recover the lost parts.
    """
    raw = await request.body()
    meta = {"w4": width4, "h4": height4, "w": width4 * 4, "h": height4 * 4}
    sender.assembler.put_curr_mv(frame_id, raw, meta=meta)
    return {"status": "curr_mv processed"}


@app.post("/infer_yuv")
async def infer_yuv(
    request: Request,
    w: int = Header(..., alias="X-W"),
    h: int = Header(..., alias="X-H"),
    t: int = Header(..., alias="X-T"),
):
    """
    Receive YUV data for frame t.
    This YUV is curr_yuv for frame t, and also prev_yuv for frame t+1.
    """
    raw = await request.body()
    meta = {"w": w, "h": h, "w4": w // 4, "h4": h // 4}
    # Current frame's YUV
    sender.assembler.put_curr_yuv(t, raw, meta=meta)
    # Next frame's prev_yuv
    sender.assembler.put_prev_yuv(t + 1, raw, meta=meta)
    return {"status": "YUV received"}


@app.post("/acked_frame")
async def acked_frame(
    request: Request,
    frame_id: int = Header(..., alias="frame_id"),
    is_idr: int = Header(..., alias="is_idr"),
    is_complete: int = Header(..., alias="is_complete"),
):
    """
    Handle ACK from client.

    Body format (struct):
    - frame_id (uint32)
    - is_idr (uint32)
    - n (uint32) - number of slice_ids
    - slice_ids (uint16 * n)

    The header values are for routing, actual values come from body.
    """
    data = await request.body()
    # Parse from body (matches original sender_v2.py format)
    frame_id_body, is_idr_body, n = struct.unpack_from("<III", data, 0)
    offset = 12
    slice_ids = list(struct.unpack_from("<" + "H" * n, data, offset)) if n else []

    # Periodic clearing (e.g., every 60 frames reset state)
    if frame_id_body % 60 == 0:
        sender._clear_all_state()

    # Use body values (more reliable than headers)
    sender.handle_ack(frame_id_body, is_complete == 1, slice_ids, is_idr_body == 1)

    return {"status": "ack processed"}


@app.get("/get_mask")
async def get_mask(
    request: Request,
    frame_id: int = Header(..., alias="X-T"),
    type: int = Header(..., alias="X-Type"),
    threshold: float = Header(5.0, alias="X-Threshold"),
):
    """
    Get refresh mask for current frame using JND model.

    Args:
        frame_id: Current frame index
        type: Mask type (for different threshold strategies)
        threshold: Perceptual error threshold for refresh decision

    Returns:
        Binary mask in body (block-level: H/16 x W/16), with dimensions in headers
    """
    # Try to get current Y from cache for JND calculation
    curr_y = None
    prev_frame = sender.cache.get_frame(frame_id - 1)
    if prev_frame is not None and prev_frame.curr_yuv is not None:
        h = prev_frame.meta.get('h', 144)
        w = prev_frame.meta.get('w', 176)
        curr_y, _, _ = decode_yuv_bytes(prev_frame.curr_yuv, h, w)

    with sender.cache.pause_timer():
        refresh_map = sender.get_refresh_map(frame_id, threshold, curr_y=curr_y)

    if refresh_map is None:
        return {"mask_t": None}

    content = refresh_map.tobytes(order='C')
    headers = {
        "X-Height": str(refresh_map.shape[0]),
        "X-Width": str(refresh_map.shape[1]),
        "X-Dtype": "uint8"
    }
    return Response(content=content, media_type="application/octet-stream", headers=headers)


@app.post("/slice_first_mb")
async def slice_first_mb(
    request: Request,
    width: int = Header(..., alias="X-Width"),
    height: int = Header(..., alias="X-Height"),
    slice_num: int = Header(..., alias="X-slice_num"),
):
    """
    Set slice masks configuration from first_mb addresses.

    Body: uint16 array of first_mb addresses for each slice.
    """
    data = await request.body()
    if len(data) % 2 != 0:
        return {"ok": False, "err": "bad body size"}

    # Clear refresh masks when new slice config arrives
    sender.error_tracker.clear_refresh_masks_after(-1)  # Clear all

    addrs = list(struct.unpack("!" + "H" * (len(data) // 2), data))

    try:
        sender.set_slice_masks(width, height, addrs)
    except Exception as e:
        return {"ok": False, "err": str(e)}

    return {
        "ok": True,
        "slice_cnt_header": int(slice_num),
        "slice_addrs": addrs
    }


@app.get("/stats")
async def get_stats():
    """Get sender statistics"""
    cache_stats = sender.cache.get_stats()
    error_stats = sender.error_tracker.get_stats()

    return {
        "cache": cache_stats,
        "error": error_stats,
        "current_frame": sender.current_frame_idx,
        "pending_refreshes": list(sender.pending_refreshes.keys()),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
"""
Resilient sender pipeline that rebuilds lost slices and issues refresh masks.

Key features compared with sender_v2.py:
- Tracks pending refresh masks and rolls them back when the refresh frame is lost.
- Handles consecutive losses by re-applying failed refresh errors before computing
  the current frame's loss map.
- Reconstructs missing slices, measures error against the original YUV, and
  returns macroblock-level refresh masks.
"""

import asyncio
import os
import struct
import time
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Header, Request
from fastapi.responses import Response

from frame import warp_prev_frame_yuv420_with_block_mv_nobatch
from frame_cache import CachedFrame, FrameAssembler, UnackedFrameCache
from global_state import YUVFrame
from jnd_mask import PatchMaskGenerator
from mask_propagation import backward_warp_mask_fast
from models.block_predictor_lite import LightMVPredictor
from models.mv_refine_dcn import MVRefineNet_DCN
from yuv_block_mask import block_mask_upsample, block_reduce_sum_abs_torch


torch.cuda.empty_cache()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_tensor_normalized(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr).float() / 255.0


def _mv_to_tensor(mv: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mv.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)


def decode_mv(frame: CachedFrame) -> np.ndarray:
    meta = frame.meta or {}
    w4, h4 = meta.get("width4"), meta.get("height4")
    if w4 is None or h4 is None:
        raise ValueError("missing width4/height4 in frame meta")
    mv_flat = np.frombuffer(frame.prev_mv, dtype=np.int16)
    N = w4 * h4
    mvx = mv_flat[:N].reshape((h4, w4))
    mvy = mv_flat[N:].reshape((h4, w4))
    mv = np.stack([mvx, mvy], axis=-1)
    return (mv >> 2).astype(np.float32)


def _extract_yuv_planes(raw_yuv: bytes, h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_sz = h * w
    uv_sz = (h // 2) * (w // 2)
    y = np.frombuffer(raw_yuv[:y_sz], dtype=np.uint8).reshape((h, w)).copy()
    u = np.frombuffer(raw_yuv[y_sz:y_sz + uv_sz], dtype=np.uint8).reshape((h // 2, w // 2)).copy()
    v = np.frombuffer(raw_yuv[y_sz + uv_sz:], dtype=np.uint8).reshape((h // 2, w // 2)).copy()
    return y, u, v


def _get_mv_tensor(frame: CachedFrame) -> torch.Tensor:
    if isinstance(frame.prev_mv, bytes):
        mv = decode_mv(frame)
    else:
        mv = frame.prev_mv.astype(np.float32)
    return _mv_to_tensor(mv)


@dataclass
class PendingRefresh:
    blk_up: np.ndarray
    saved_y: torch.Tensor
    saved_u: torch.Tensor
    saved_v: torch.Tensor
    base_frame: int


class SliceMaskStore:
    def __init__(self):
        self._masks: Dict[int, Dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    async def reset_and_build(self, width: int, height: int, first_mbs: List[int]):
        async with self._lock:
            self._masks.clear()
            self._build(width, height, first_mbs)

    def _build(self, width: int, height: int, first_mbs: List[int]):
        if not first_mbs:
            raise ValueError("empty first_mbs")

        total_mbs = width * height
        indexed = list(enumerate(first_mbs))
        indexed.sort(key=lambda x: x[1])
        sorted_idx = [i for i, _ in indexed]
        sorted_first = [v for _, v in indexed]

        for i, mb in enumerate(sorted_first):
            if mb < 0 or mb >= total_mbs:
                raise ValueError(f"first_mb out of range: {mb}")
            if i > 0 and mb <= sorted_first[i - 1]:
                raise ValueError("first_mbs must be strictly increasing")

        ranges = []
        for i, start in enumerate(sorted_first):
            end = sorted_first[i + 1] if i + 1 < len(sorted_first) else total_mbs
            ranges.append((start, end))

        for order_idx, (start, end) in enumerate(ranges):
            slice_idx = sorted_idx[order_idx]
            flat = np.zeros((total_mbs,), dtype=np.uint8)
            flat[start:end] = 1
            mask = flat.reshape((height, width))
            self._masks[slice_idx] = {
                "mask": mask,
                "mb_range": (start, end),
            }

    def build_slice_mask(self, acked: Optional[List[int]]) -> Optional[np.ndarray]:
        if not acked:
            return None
        mask = None
        for idx in acked:
            slice_mask = self._masks.get(idx, {}).get("mask")
            if slice_mask is None:
                continue
            mask = slice_mask if mask is None else (mask | slice_mask)
        return mask


class ErrorTracker:
    def __init__(self):
        self.latest: Optional[YUVFrame] = None
        self.history: Dict[int, YUVFrame] = {}
        self._lock = threading.RLock()

    def reset(self):
        with self._lock:
            self.latest = None
            self.history.clear()

    def update_with_diff(self, diff: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], frame_id: int):
        with self._lock:
            y, u, v = diff
            frame = YUVFrame(error_y=y, error_u=u, error_v=v, error_frame_idx=frame_id)
            self.latest = frame
            self.history[frame_id] = frame

    def apply_refresh(self, blk_up: np.ndarray, frame_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._lock:
            if self.latest is None:
                return (
                    torch.zeros(0, device=DEVICE),
                    torch.zeros(0, device=DEVICE),
                    torch.zeros(0, device=DEVICE),
                )
            blk_bool = torch.as_tensor(blk_up, device=self.latest.error_y.device, dtype=torch.bool)
            saved_y = self.latest.error_y[blk_bool].clone()
            saved_u = self.latest.error_u[blk_bool].clone()
            saved_v = self.latest.error_v[blk_bool].clone()
            self.latest.error_y[blk_bool] = 0
            self.latest.error_u[blk_bool] = 0
            self.latest.error_v[blk_bool] = 0
            self.latest.error_frame_idx = frame_id
            self.history[frame_id] = self.latest
        return saved_y, saved_u, saved_v

    def restore(self, blk_up: np.ndarray, saved: PendingRefresh):
        with self._lock:
            if self.latest is None:
                return
            blk_bool = torch.as_tensor(blk_up, device=self.latest.error_y.device, dtype=torch.bool)
            self.latest.error_y[blk_bool] += saved.saved_y
            self.latest.error_u[blk_bool] += saved.saved_u
            self.latest.error_v[blk_bool] += saved.saved_v
            self.history[self.latest.error_frame_idx] = self.latest

    def warp_forward(self, mv: np.ndarray, frame_id: int, refresh_mask: Optional[np.ndarray] = None):
        with self._lock:
            if self.latest is None:
                return
            warped_y = backward_warp_mask_fast(self.latest.error_y, mv)
            warped_u = backward_warp_mask_fast(self.latest.error_u, mv)
            warped_v = backward_warp_mask_fast(self.latest.error_v, mv)
            if refresh_mask is not None:
                blk_bool = torch.as_tensor(refresh_mask, device=warped_y.device, dtype=torch.bool)
                warped_y[blk_bool] = 0
                warped_u[blk_bool] = 0
                warped_v[blk_bool] = 0
            frame = YUVFrame(error_y=warped_y, error_u=warped_u, error_v=warped_v, error_frame_idx=frame_id)
            self.latest = frame
            self.history[frame_id] = frame

    def get_or_warp_to(self, target_frame_id: int, snapshot: List[CachedFrame], refresh_mgr: "RefreshManager") -> Optional[YUVFrame]:
        with self._lock:
            # Direct hit
            if target_frame_id in self.history:
                self.latest = self.history[target_frame_id]
                return self.latest

            if self.latest is None:
                return None

            prev = self.latest
            frames = sorted(snapshot, key=lambda f: f.frame_id)
            for frame in frames:
                f_idx = frame.frame_id - 1
                if f_idx <= prev.error_frame_idx:
                    continue
                mv_np = decode_mv(frame) if isinstance(frame.prev_mv, bytes) else frame.prev_mv
                mask_for_frame = refresh_mgr.mask_for(frame.frame_id)
                # Bring back pending refresh errors before warping forward.
                py, pu, pv = refresh_mgr.virtual_restore(prev.error_y, prev.error_u, prev.error_v)
                warped_y = backward_warp_mask_fast(py, mv_np)
                warped_u = backward_warp_mask_fast(pu, mv_np)
                warped_v = backward_warp_mask_fast(pv, mv_np)
                if mask_for_frame is not None:
                    blk_bool = torch.as_tensor(mask_for_frame, device=warped_y.device, dtype=torch.bool)
                    warped_y[blk_bool] = 0
                    warped_u[blk_bool] = 0
                    warped_v[blk_bool] = 0
                prev = YUVFrame(error_y=warped_y, error_u=warped_u, error_v=warped_v, error_frame_idx=f_idx)
                self.history[f_idx] = prev
                self.latest = prev
                if f_idx == target_frame_id:
                    return prev

            return self.history.get(target_frame_id)


class RefreshManager:
    def __init__(self):
        self.pending: Dict[int, PendingRefresh] = {}

    def reset(self):
        self.pending.clear()

    def schedule(self, refresh_frame_id: int, blk_up: np.ndarray, saved_y: torch.Tensor, saved_u: torch.Tensor, saved_v: torch.Tensor, base_frame: int):
        self.pending[refresh_frame_id] = PendingRefresh(
            blk_up=blk_up,
            saved_y=saved_y,
            saved_u=saved_u,
            saved_v=saved_v,
            base_frame=base_frame,
        )

    def commit(self, refresh_frame_id: int):
        self.pending.pop(refresh_frame_id, None)

    def rollback_if_needed(self, lost_frame_id: int, tracker: ErrorTracker):
        pending = self.pending.pop(lost_frame_id, None)
        if pending is None:
            return
        tracker.restore(pending.blk_up, pending)

    def mask_for(self, frame_id: int) -> Optional[np.ndarray]:
        pending = self.pending.get(frame_id)
        return pending.blk_up if pending else None

    def virtual_restore(self, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Re-add errors that were optimistically cleared but refresh not yet ACKed/lost.
        out_y, out_u, out_v = y.clone(), u.clone(), v.clone()
        for fid, pen in self.pending.items():
            blk_bool = torch.as_tensor(pen.blk_up, device=out_y.device, dtype=torch.bool)
            if pen.saved_y.numel() == 0:
                continue
            out_y[blk_bool] += pen.saved_y.to(out_y.device)
            out_u[blk_bool] += pen.saved_u.to(out_u.device)
            out_v[blk_bool] += pen.saved_v.to(out_v.device)
        return out_y, out_u, out_v


class ResilientMVSender:
    def __init__(self):
        self.slice_masks = SliceMaskStore()
        self.error_tracker = ErrorTracker()
        self.refresh_mgr = RefreshManager()
        self.generator = PatchMaskGenerator(patch_size=16)

        self.model = LightMVPredictor()
        ckpt = "/home/jinxirun/workspace/mv_predictor/Vimeo_Blcok_prediction_200.pth"
        self.model.load_state_dict(torch.load(ckpt, map_location=DEVICE), strict=False)
        self.model.to(DEVICE).eval()

        self.model_ref = MVRefineNet_DCN()
        ckpt_ref = "/home/jinxirun/workspace/mv_predictor/Vimeo_ec_mv_comp_epoch_50.pth"
        self.model_ref.load_state_dict(torch.load(ckpt_ref, map_location=DEVICE), strict=False)
        self.model_ref.to(DEVICE).eval()

        dummy = torch.zeros(1, 2, 64, 64, device=DEVICE)
        with torch.no_grad():
            _ = self.model(dummy)

        # Extend timeout to allow heavy repair; pause_timer also used during on_loss.
        self.cache = UnackedFrameCache(timeout_ms=400, on_loss=self.on_loss)
        self.assembler = FrameAssembler(self.cache)

    # ------------------------------------------------------------------
    # Core helpers
    # ------------------------------------------------------------------
    def _warp_frame(self, mv_tensor: torch.Tensor, prev_y: np.ndarray, u: np.ndarray, v: np.ndarray):
        # Expect mv_tensor shape [2,H4,W4]; if batched, squeeze.
        if mv_tensor.dim() == 4 and mv_tensor.size(0) == 1:
            mv_tensor = mv_tensor.squeeze(0)
        if mv_tensor.dim() != 3 or mv_tensor.size(0) != 2:
            print(f"[warp_frame-error] mv shape invalid: {tuple(mv_tensor.shape)} expected [2,H4,W4]")
            raise ValueError("mv shape invalid")

        mv_tensor = mv_tensor.float().to(DEVICE)
        h4 = prev_y.shape[0] // 4
        w4 = prev_y.shape[1] // 4
        mv_slice = mv_tensor[:, :h4, :w4]
        print(f"[warp_frame] mv shape={tuple(mv_slice.shape)} h4={h4} w4={w4}")
        yuv_warp, _, _ = warp_prev_frame_yuv420_with_block_mv_nobatch(
            _to_tensor_normalized(prev_y).to(DEVICE),
            _to_tensor_normalized(u).to(DEVICE),
            _to_tensor_normalized(v).to(DEVICE),
            mv_slice,
        )
        return yuv_warp

    def _diff_map(self, warped: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], curr_y: np.ndarray, u: np.ndarray, v: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_warp, u_warp, v_warp = warped
        y_warp = (y_warp * 255.0).clamp(0, 255).to(torch.uint8)
        u_warp = (u_warp * 255.0).clamp(0, 255).to(torch.uint8)
        v_warp = (v_warp * 255.0).clamp(0, 255).to(torch.uint8)

        Y = torch.from_numpy(curr_y).to(torch.uint8).to(DEVICE)
        U = torch.from_numpy(u).to(torch.uint8).to(DEVICE)
        V = torch.from_numpy(v).to(torch.uint8).to(DEVICE)

        diffY = (y_warp.to(torch.int16) - Y.to(torch.int16))
        diffU = (u_warp.to(torch.int16) - U.to(torch.int16))
        diffV = (v_warp.to(torch.int16) - V.to(torch.int16))

        bs = 1
        h, w = Y.shape
        ph = h % bs + h
        pw = w % bs + w
        pdiffY = torch.zeros((ph, pw), dtype=diffY.dtype, device=DEVICE)
        pdiffY[:h, :w] = diffY
        mY = block_reduce_sum_abs_torch(pdiffY, bs)

        h, w = U.shape
        ph = h % bs + h
        pw = w % bs + w
        pdiffU = torch.zeros((ph, pw), dtype=diffU.dtype, device=DEVICE)
        pdiffU[:h, :w] = diffU
        pdiffV = torch.zeros((ph, pw), dtype=diffV.dtype, device=DEVICE)
        pdiffV[:h, :w] = diffV
        mU = block_reduce_sum_abs_torch(pdiffU, bs=bs)
        mV = block_reduce_sum_abs_torch(pdiffV, bs=bs)
        mU = mU.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        mV = mV.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        return mY, mU, mV

    def _predict_mv(self, frame: CachedFrame) -> torch.Tensor:
        mv_in = _get_mv_tensor(frame)
        with torch.no_grad():
            pred = self.model(mv_in)
        out = pred[0].round()
        return out

    def _refine_with_slice_mask(self, pred: torch.Tensor, frame: CachedFrame, mask_4: np.ndarray) -> torch.Tensor:
        frame_next = self.cache.get(frame.frame_id + 1)
        if frame_next is None:
            return pred
        mv_next_tensor = _get_mv_tensor(frame_next)
        block_mask = torch.from_numpy(np.repeat(mask_4[None, None, :, :], 2, axis=1)).to(DEVICE).float()
        concat_mv = mv_next_tensor * block_mask + pred.unsqueeze(0) * (1 - block_mask)
        with torch.no_grad():
            refined, _ = self.model_ref(torch.cat([concat_mv, block_mask[:, :1, :, :]], dim=1))
        refined_np = refined[0].round().detach().cpu().numpy()
        mv_next_np = mv_next_tensor[0].detach().cpu().numpy()
        mask_4_ch = mask_4[None, :, :].astype(refined_np.dtype)
        out_mv = refined_np * (1 - mask_4_ch) + mv_next_np * mask_4_ch
        self.cache.update_mv(frame.frame_id + 1, np.transpose(out_mv, (1, 2, 0)))
        return refined[0].round()

    # ------------------------------------------------------------------
    # Loss handling and refresh
    # ------------------------------------------------------------------
    def on_loss(self, lost_frame: CachedFrame, snapshot: List[CachedFrame]):
        # Pause timers during heavy loss handling to avoid cascading timeouts.
        with self.cache.pause_timer():
            try:
                # Roll back if this frame was expected to refresh previous blocks
                self.refresh_mgr.rollback_if_needed(lost_frame.frame_id, self.error_tracker)

                has_partial_ack = lost_frame.acked_slice is not None and len(lost_frame.acked_slice) > 0
                meta = lost_frame.meta or {}
                h, w = meta.get("h"), meta.get("w")
                if h is None or w is None:
                    return

                # Get cumulative error propagated to this frame (before adding new diff)
                base_err = self.error_tracker.get_or_warp_to(lost_frame.frame_id - 1, snapshot, self.refresh_mgr)
                if base_err is None:
                    base_y = torch.zeros((h, w), device=DEVICE)
                    base_u = torch.zeros((h, w), device=DEVICE)
                    base_v = torch.zeros((h, w), device=DEVICE)
                else:
                    base_y = base_err.error_y
                    base_u = base_err.error_u
                    base_v = base_err.error_v

                mv_pred = self._predict_mv(lost_frame)
                mask_16 = None
                if has_partial_ack:
                    mask = self.slice_masks.build_slice_mask(lost_frame.acked_slice)
                    if mask is None:
                        mask = np.zeros((h // 16, w // 16), dtype=np.uint8)
                    mask_4 = np.repeat(np.repeat(mask, 4, axis=0), 4, axis=1)
                    mask_16 = np.repeat(np.repeat(mask, 16, axis=0), 16, axis=1)
                    mv_pred = self._refine_with_slice_mask(mv_pred, lost_frame, mask_4)

                prev_y, u, v = _extract_yuv_planes(lost_frame.prev_yuv, h, w)
                curr_y, _, _ = _extract_yuv_planes(lost_frame.curr_yuv, h, w)
                warped = self._warp_frame(mv_pred, prev_y, u, v)
                diff_map = self._diff_map(warped, curr_y, u, v)

                if mask_16 is not None:
                    mask_bool = torch.as_tensor(mask_16, device=diff_map[0].device, dtype=torch.bool)
                    diff_map = (
                        diff_map[0].clone(),
                        diff_map[1].clone(),
                        diff_map[2].clone(),
                    )
                    diff_map[0][mask_bool] = 0
                    diff_map[1][mask_bool] = 0
                    diff_map[2][mask_bool] = 0

                cum_y = base_y + diff_map[0]
                cum_u = base_u + diff_map[1]
                cum_v = base_v + diff_map[2]
                self.error_tracker.update_with_diff((cum_y, cum_u, cum_v), lost_frame.frame_id)

                refresh_blk = self._build_refresh_mask((cum_y, cum_u, cum_v), curr_y, lost_frame.frame_id)
                if refresh_blk is not None:
                    blk_up = block_mask_upsample(refresh_blk)
                    saved = self.error_tracker.apply_refresh(blk_up, lost_frame.frame_id)
                    self.refresh_mgr.schedule(lost_frame.frame_id + 1, blk_up, *saved, base_frame=lost_frame.frame_id)

                # Propagate errors to any later cached frames to keep history coherent
                for frame in sorted(snapshot, key=lambda f: f.frame_id):
                    if frame.frame_id <= lost_frame.frame_id:
                        continue
                    mv_np = decode_mv(frame) if isinstance(frame.prev_mv, bytes) else frame.prev_mv
                    mask_for_frame = self.refresh_mgr.mask_for(frame.frame_id)
                    self.error_tracker.warp_forward(mv_np, frame.frame_id - 1, mask_for_frame)
            except Exception as exc:
                # Keep worker alive even if a single frame fails processing.
                print(f"[LOSS-error] frame_id={lost_frame.frame_id} err={exc}")

    def _build_refresh_mask(self, diff_map: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], curr_y: np.ndarray, frame_id: int) -> Optional[np.ndarray]:
        y_err, u_err, v_err = diff_map
        blk = self.generator.get_mask_from_diffyuv_map_torch(
            y_err,
            y_ref=torch.from_numpy(curr_y).to(DEVICE),
            diff_u=u_err,
            diff_v=v_err,
            threshold_y=0.0,
            threshold_uv=8.0,
            id=0,
            fid=frame_id,
        )
        if blk.numel() == 0:
            return None
        return blk.cpu().numpy()

    # ------------------------------------------------------------------
    # API helpers
    # ------------------------------------------------------------------
    def clear_state(self):
        self.error_tracker.reset()
        self.refresh_mgr.reset()
        self.cache.repair_buf = {}


app = FastAPI()
sender = ResilientMVSender()


@app.post("/infer_mv")
async def infer_mv(
    request: Request,
    width4: int = Header(..., alias="X-Width4"),
    height4: int = Header(..., alias="X-Height4"),
    frame_id: int = Header(..., alias="X-T"),
    dtype: str = Header("int16", alias="X-Dtype"),
):
    raw = await request.body()
    sender.assembler.put_mv(frame_id + 1, raw, meta={"width4": width4, "height4": height4, "dtype": dtype})
    return {"status": "MV processed"}


@app.post("/infer_yuv")
async def infer_yuv(
    request: Request,
    w: int = Header(..., alias="X-W"),
    h: int = Header(..., alias="X-H"),
    t: int = Header(..., alias="X-T"),
):
    raw = await request.body()
    sender.assembler.put_curr_yuv(t, raw, meta={"w": w, "h": h, "t": t})
    sender.assembler.put_prev_yuv(t + 1, raw, meta={"w": w, "h": h, "t": t})
    return {"status": "YUV received"}


@app.post("/acked_frame")
async def acked_frame(
    request: Request,
    frame_id: int = Header(..., alias="frame_id"),
    is_idr: int = Header(..., alias="is_idr"),
    is_complete: int = Header(..., alias="is_complete"),
):
    data = await request.body()
    frame_id, is_idr, n = struct.unpack_from("<III", data, 0)
    offs = 12
    slice_ids = list(struct.unpack_from("<" + "H" * n, data, offs)) if n else []

    if frame_id % 60 == 0:
        sender.clear_state()

    if is_complete == 1:
        sender.cache.ack(frame_id)
        sender.refresh_mgr.commit(frame_id)
    else:
        sender.cache.ack_slice(frame_id, slice_ids)

    if is_idr:
        sender.clear_state()
    return {"status": "acked processed"}


def _get_mask_sync(frame_id: int, type1: int):
    snapshot = sender.cache.snapshot()
    error_state = sender.error_tracker.get_or_warp_to(frame_id - 1, snapshot, sender.refresh_mgr)
    if error_state is None:
        return None
    curr_frame = sender.cache.get(frame_id - 1)
    if curr_frame is None:
        return None
    meta = curr_frame.meta or {}
    h, w = meta.get("h"), meta.get("w")
    if h is None or w is None:
        return None

    # Include still-pending refresh errors when computing mask (do not mutate state).
    ey, eu, ev = sender.refresh_mgr.virtual_restore(
        error_state.error_y, error_state.error_u, error_state.error_v
    )

    curr_y, _, _ = _extract_yuv_planes(curr_frame.curr_yuv, h, w)
    blk = sender.generator.get_mask_from_diffyuv_map_torch(
        ey,
        y_ref=torch.from_numpy(curr_y).to(DEVICE),
        diff_u=eu,
        diff_v=ev,
        threshold_y=5.0,
        threshold_uv=8.0,
        id=type1,
        fid=frame_id - 1,
    )
    if blk.numel() == 0:
        return None
    blk = blk.cpu().numpy()
    return blk


@app.get("/get_mask")
async def get_mask(
    request: Request,
    frame_id: int = Header(..., alias="X-T"),
    type: int = Header(..., alias="X-Type"),
):
    with sender.cache.pause_timer():
        loop = asyncio.get_event_loop()
        mask = await loop.run_in_executor(None, _get_mask_sync, frame_id, type)
    if mask is None:
        print(f"[get_mask] fid={frame_id} no mask generated")
        return {"mask_t": None}
    print(f"[get_mask] fid={frame_id} return mask shape={mask.shape} sum={mask.sum()} max={mask.max() if mask.size>0 else 'n/a'}")
    content = mask.tobytes(order="C")
    headers = {
        "X-Height": str(mask.shape[0]),
        "X-Width": str(mask.shape[1]),
        "X-Dtype": "uint8",
    }
    return Response(content=content, media_type="application/octet-stream", headers=headers)


@app.post("/slice_first_mb")
async def slice_first_mb(
    request: Request,
    width: int = Header(..., alias="X-Width"),
    height: int = Header(..., alias="X-Height"),
    slice_num: int = Header(..., alias="X-slice_num"),
):
    data = await request.body()
    if len(data) % 2 != 0:
        return {"ok": False, "err": "bad body size"}
    addrs = list(struct.unpack("!" + "H" * (len(data) // 2), data))
    try:
        await sender.slice_masks.reset_and_build(width, height, addrs)
    except Exception as exc:
        return {"ok": False, "err": str(exc)}
    sender.refresh_mgr.reset()
    return {
        "ok": True,
        "slice_cnt_header": int(slice_num),
        "slice_addrs": addrs,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

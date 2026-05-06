import os
import re
import math
import time
import struct
import random
import asyncio
from typing import List, Dict, Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import uvicorn
from PIL import Image
from numba import njit, prange
from pydantic import BaseModel
from fastapi import FastAPI, Request, Header
from fastapi.responses import Response

from frame import warp_prev_frame_yuv420_with_block_mv_nobatch
from yuv_block_mask import (
    block_reduce_mse, build_mask, save_mask_blk_bin,
    block_reduce_sum_abs, block_majority_downsample,
    block_mask_upsample, block_reduce_sum_abs_torch
)
from models.block_predictor_lite import LightMVPredictor
from models.mv_refine_dcn import MVRefineNet_DCN
from global_state import YUV_GLOBAL, YUV_LOCK, YUVFrame, accumulated_error_maps_history, refresh_masks
from mask_propagation import backward_warp_mask, show_img, backward_warp_mask_fast
from frame_cache import UnackedFrameCache, CachedFrame, FrameAssembler

torch.cuda.empty_cache()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt_path = '/home/jinxirun/workspace/mv_predictor/Vimeo_Blcok_prediction_200.pth'
model = LightMVPredictor()
model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
model.to(device)
model.eval()

model_ref = MVRefineNet_DCN()
ckpt_path = '/home/jinxirun/workspace/mv_predictor/Vimeo_ec_mv_comp_epoch_50.pth'

model_ref.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)

model_ref.to(device)


dummy = torch.zeros(1, 2, 64, 64).to(device)
with torch.no_grad():
    _ = model(dummy)


def _to_tensor_normalized(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr).float() / 255.0


def _mv_to_input_tensor(mv: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mv.transpose(2, 0, 1)).unsqueeze(0).to(device)


def decode_yuv(frame: CachedFrame):
    w, h = frame.meta["w"], frame.meta["h"]
    y_size = w * h
    uv_size = (w // 2) * (h // 2)
    raw = frame.yuv
    y = np.frombuffer(raw[:y_size], dtype=np.uint8).reshape((h, w))
    u = np.frombuffer(raw[y_size:y_size + uv_size], dtype=np.uint8).reshape((h // 2, w // 2))
    v = np.frombuffer(raw[y_size + uv_size:], dtype=np.uint8).reshape((h // 2, w // 2))
    return y, u, v


def decode_mv(frame: CachedFrame) -> np.ndarray:
    w4, h4 = frame.meta["width4"], frame.meta["height4"]
    mv_flat = np.frombuffer(frame.prev_mv, dtype=np.int16)
    N = w4 * h4
    mvx = mv_flat[:N].reshape((h4, w4))
    mvy = mv_flat[N:].reshape((h4, w4))
    mv = np.stack([mvx, mvy], axis=-1)

    #mv.tofile(f"./motion_vector/frame_{frame.frame_id}_144x176.mv")
    return (mv >> 2).astype(np.float32)


def _get_mv_from_frame(frame: CachedFrame) -> np.ndarray:
    if isinstance(frame.prev_mv, bytes):
        mv = decode_mv(frame)
        return _mv_to_input_tensor(mv)

    mv = frame.prev_mv.astype(np.float32)
    return torch.from_numpy(mv).permute(2,0,1).unsqueeze(0).to(device)


def _extract_yuv_planes(raw_yuv: bytes, h: int, w: int):
    y_size = w * h
    uv_size = (w // 2) * (h // 2)
    y = np.frombuffer(raw_yuv[:y_size], dtype=np.uint8).reshape((h, w)).copy()
    u = np.frombuffer(raw_yuv[y_size:y_size + uv_size], dtype=np.uint8).reshape((h // 2, w // 2)).copy()
    v = np.frombuffer(raw_yuv[y_size + uv_size:], dtype=np.uint8).reshape((h // 2, w // 2)).copy()
    return y, u, v


def draw_grid(mask, block=16, color=(0,0,255), thickness=1, out="mask_grid.png"):
    mask = (mask > 0).astype(np.uint8)
    H, W = mask.shape
    vis = cv2.cvtColor(mask*255, cv2.COLOR_GRAY2BGR)
    for x in range(0, W, block):
        cv2.line(vis, (x, 0), (x, H-1), color, thickness)
    for y in range(0, H, block):
        cv2.line(vis, (0, y), (W-1, y), color, thickness)
    cv2.imwrite(out, vis)
    return vis


class MVSender:
    def __init__(self):
        self.SLICE_MASKS: Dict[int, Any] = {}
        self.SLICE_MASKS_LOCK = asyncio.Lock()
        self.pending_refreshes: Dict[int, dict] = {}
        os.makedirs(f"./masks_p", exist_ok=True)
        os.makedirs(f"./masks_p_del", exist_ok=True)
        os.makedirs(f"./masks_p_full", exist_ok=True)
        os.makedirs(f"./masks_p_gray", exist_ok=True)

    def build_and_save_slice_masks(self, width: int, height: int, first_mbs: List[int]):
        if not first_mbs:
            raise ValueError("empty first_mbs")

        mb_w = width
        mb_h = height
        total_mbs = mb_w * mb_h

        indexed = list(enumerate(first_mbs))
        indexed.sort(key=lambda x: x[1])

        sorted_slice_idxs = [i for i, _ in indexed]
        sorted_first_mbs = [v for _, v in indexed]

        for i, mb in enumerate(sorted_first_mbs):
            if mb < 0 or mb >= total_mbs:
                raise ValueError(f"first_mb out of range: {mb}")
            if i > 0 and mb <= sorted_first_mbs[i - 1]:
                raise ValueError("first_mbs must be strictly increasing")

        ranges = []
        for i, start in enumerate(sorted_first_mbs):
            end = sorted_first_mbs[i + 1] if i + 1 < len(sorted_first_mbs) else total_mbs
            ranges.append((start, end))

        for order_idx, (start, end) in enumerate(ranges):
            slice_idx = sorted_slice_idxs[order_idx]

            flat = np.zeros((total_mbs,), dtype=np.uint8)
            flat[start:end] = 1
            mask = flat.reshape((mb_h, mb_w))

            self.SLICE_MASKS[slice_idx] = {
                "slice_idx": slice_idx,
                "first_mb": start,
                "mb_range": (start, end),
                "mb_w": mb_w,
                "mb_h": mb_h,
                "mask": mask,
            }

    def _build_slice_mask(self, acked_slices: List[int]) -> np.ndarray:
        mask = None
        for idx in acked_slices:
            slice_mask = self.SLICE_MASKS[idx]["mask"]
            mask = slice_mask if mask is None else (mask | slice_mask)
        return mask

    def warp_frame(self, mv, Y, U, V):
        mv = mv.float().to(device)
        h, w = Y.shape
        yuv_warp, valids, holes = warp_prev_frame_yuv420_with_block_mv_nobatch(
            Y.to(device), U.to(device), V.to(device), mv[:,:h//4,:w//4]
        )
        return (yuv_warp[0], yuv_warp[1], yuv_warp[2])

    def warping_pix_diff(self, mv, diff, frame_id):
        warped_Y_mask = backward_warp_mask_fast(diff[0], mv)
        # BUG #5 fix: warp U/V spatially too — they are already at full
        # Y resolution (upsampled in update_error_map) so the same MV applies.
        warped_U_mask = backward_warp_mask_fast(diff[1], mv)
        warped_V_mask = backward_warp_mask_fast(diff[2], mv)

        if frame_id in refresh_masks:
            #print(f"GET REFRESH MASK {frame_id}")
            mask = refresh_masks[frame_id]
            warped_Y_mask[mask.astype(bool)] = 0
            warped_U_mask[mask.astype(bool)] = 0
            warped_V_mask[mask.astype(bool)] = 0

        return (warped_Y_mask, warped_U_mask, warped_V_mask)

    def update_error_map(self, yuv_warp, Y, U, V, frame_id, mask=None):
        y_warp, u_warp, v_warp = yuv_warp
        y_warp = (y_warp * 255.0).clamp(0, 255).to(torch.uint8)
        u_warp = (u_warp * 255.0).clamp(0, 255).to(torch.uint8)
        v_warp = (v_warp * 255.0).clamp(0, 255).to(torch.uint8)
        Y = Y.to(torch.uint8).to(device)
        U = U.to(torch.uint8).to(device)
        V = V.to(torch.uint8).to(device)

        bs = 1
        diffY = (y_warp.to(torch.int16) - Y.to(torch.int16))
        h, w = Y.shape
        ph = h % bs + h
        pw = w % bs + w

        pdiffY = torch.zeros((ph, pw), dtype=diffY.dtype, device=diffY.device)
        pdiffY[:h, :w] = diffY
        mY = block_reduce_sum_abs_torch(pdiffY, bs)
        diffU = u_warp.to(torch.int16) - U.to(torch.int16)
        diffV = v_warp.to(torch.int16) - V.to(torch.int16)
        h, w = U.shape
        ph = h % bs + h
        pw = w % bs + w
        pdiffU = torch.zeros((ph, pw), dtype=diffU.dtype, device=diffU.device)
        pdiffU[:h, :w] = diffU
        pdiffV = torch.zeros((ph, pw), dtype=diffV.dtype, device=diffV.device)
        pdiffV[:h, :w] = diffV
        mU = block_reduce_sum_abs_torch(pdiffU, bs=bs)
        mV = block_reduce_sum_abs_torch(pdiffV, bs=bs)
        mU = mU.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        mV = mV.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)

        if mask is not None:
            mY[mask.astype(bool)] = 0
            mU[mask.astype(bool)] = 0
            mV[mask.astype(bool)] = 0

        global YUV_GLOBAL, accumulated_error_maps_history

        if YUV_GLOBAL is None:
            YUV_GLOBAL = YUVFrame(error_y=mY, error_u=mU, error_v=mV, error_frame_idx=frame_id)
            accumulated_error_maps_history[frame_id] = YUV_GLOBAL
        else:
            if (frame_id - 1) in accumulated_error_maps_history:
                ef = accumulated_error_maps_history[frame_id - 1]
                YUV_GLOBAL = YUVFrame(
                    error_y=mY + ef.error_y,
                    error_u=mU + ef.error_u,
                    error_v=mV + ef.error_v,
                    error_frame_idx=frame_id
                )
            else:
                YUV_GLOBAL = YUVFrame(
                    error_y=mY, error_u=mU, error_v=mV,
                    error_frame_idx=frame_id
                )

            accumulated_error_maps_history[frame_id] = YUV_GLOBAL

    def get_latest_yuv(self):
        frame = YUV_GLOBAL
        if frame is None:
            return None
        return frame.error_y, frame.error_u, frame.error_v, frame.error_frame_idx

    def _run_warp_and_update_error(self, pred_mv, prev_y, u, v, curr_y, frame_id, mask_16=None):
        yuv_warped = self.warp_frame(
            pred_mv,
            _to_tensor_normalized(prev_y),
            _to_tensor_normalized(u),
            _to_tensor_normalized(v)
        )
        self.update_error_map(
            yuv_warped,
            torch.from_numpy(curr_y),
            torch.from_numpy(u),
            torch.from_numpy(v),
            frame_id,
            mask_16
        )

    def get_refresh_mask(self, error, Y, id, type1, generator):
        h, w = error[0].shape
        #error_y = error[0].cpu().numpy()
        #norm = (error_y - error_y.min()) / (error_y.ptp() + 1e-9)
        #Image.fromarray((norm*255).astype(np.uint8)).save(f"./masks_p_gray/mask_gray_{id}.png")

        blk = generator.get_mask_from_diffyuv_map_torch(
            error[0],
            y_ref=Y,
            threshold_y=5.0,
            threshold_uv=8.0,
            id = type1,
            fid = id
        )
        blk = blk.cpu().numpy()
        #Image.fromarray((blk*255).astype(np.uint8)).save(f"./masks_p_full/mask_full_{id}.png")
        blk_up = block_mask_upsample(blk)
        diff_Y = error[0][:h, :w]
        diff_U = error[1][:h, :w]
        diff_V = error[2][:h, :w]

        # Save the error at the blocks being refreshed BEFORE clearing,
        # so we can roll back if the refresh frame is lost.
        blk_bool = blk_up.astype(bool)
        saved_y = diff_Y[blk_bool].clone()
        saved_u = diff_U[blk_bool].clone()
        saved_v = diff_V[blk_bool].clone()

        # Greedy: assume refresh will succeed.
        # Clear the error and set refresh_masks immediately.
        diff_Y[blk_bool] = 0
        diff_U[blk_bool] = 0
        diff_V[blk_bool] = 0

        global YUV_GLOBAL
        YUV_GLOBAL = YUVFrame(error_y=diff_Y, error_u=diff_U, error_v=diff_V, error_frame_idx=id)

        refresh_frame_id = id + 1
        refresh_masks[refresh_frame_id] = blk_up

        # Save for rollback on loss.
        self.pending_refreshes[refresh_frame_id] = {
            "blk_up": blk_up,
            "saved_y": saved_y,
            "saved_u": saved_u,
            "saved_v": saved_v,
        }
        return blk

    def error_tracking(self, snapshot, target_frame_idx, generator):
        latest = self.get_latest_yuv()
        if latest is None:
            return None
        y, u, v, idx = latest
        prev_metric = (y, u, v)

        

        for frame in snapshot:
            if frame.frame_id > target_frame_idx:
                break
            if frame.frame_id <= idx + 1:
                continue

            # CachedFrame M stores prev_mv = MV for encoding video frame M-1.
            # Using this MV to warp the error propagates it to video frame M-1,
            # so the actual error frame index is frame.frame_id - 1.
            actual_frame = frame.frame_id - 1

            if isinstance(frame.prev_mv, bytes):
                mv = decode_mv(frame)
            else:
                mv = frame.prev_mv

            prev_metric = self.warping_pix_diff(mv, prev_metric, actual_frame)
            #error_y=prev_metric[0].cpu().numpy()
            #norm = (error_y - error_y.min()) / (error_y.ptp() + 1e-9)
            #Image.fromarray((norm*255).astype(np.uint8)).save(f"./masks_p/mask_gray_{actual_frame}.png")
            accumulated_error_maps_history[actual_frame] = YUVFrame(
                error_y=prev_metric[0],
                error_u=prev_metric[1],
                error_v=prev_metric[2],
                error_frame_idx=actual_frame
            )

        #error_y=prev_metric[0].cpu().numpy()
        #norm = (error_y - error_y.min()) / (error_y.ptp() + 1e-9)
        #Image.fromarray((norm*255).astype(np.uint8)).save(f"./masks_p/mask_gray_{idx}.png")


        return prev_metric

    def on_loss(self, ori_frame: CachedFrame, snapshot: List[CachedFrame]):
        with YUV_LOCK:
            failed_refresh = self.pending_refreshes.pop(ori_frame.frame_id, None)
            if failed_refresh is not None:
                refresh_masks.pop(ori_frame.frame_id, None)
                global YUV_GLOBAL
                if YUV_GLOBAL is not None:
                    blk_bool = failed_refresh["blk_up"].astype(bool)
                    YUV_GLOBAL.error_y[blk_bool] += failed_refresh["saved_y"]
                    YUV_GLOBAL.error_u[blk_bool] += failed_refresh["saved_u"]
                    YUV_GLOBAL.error_v[blk_bool] += failed_refresh["saved_v"]

            has_partial_ack = ori_frame.acked_slice is not None and len(ori_frame.acked_slice) > 0
            frame = self.cache.get(ori_frame.frame_id)
            if frame is None:
                return
            h, w = frame.meta["h"], frame.meta["w"]

            input_mv = _get_mv_from_frame(frame)
            #save_mv = input_mv[0].round().cpu().permute(1, 2, 0).contiguous()
            #save_mv.numpy().astype(np.int16).tofile(f"./motion_vector/frame2_{ori_frame.frame_id+1:03d}_144x176.mv")

            with torch.no_grad():
                pred = model(input_mv)

            if has_partial_ack:
                mask = self._build_slice_mask(ori_frame.acked_slice)

                mask_4 = np.repeat(np.repeat(mask, 4, axis=0), 4, axis=1)
                mask_16 = np.repeat(np.repeat(mask, 16, axis=0), 16, axis=1)
                #Image.fromarray((mask_16*255).astype(np.uint8)).save(f"./masks_p_del/mask_del_{frame.frame_id}.png")

                frame_next = self.cache.get(frame.frame_id + 1)
                mv_next_tensor = _get_mv_from_frame(frame_next)

                block_mask = torch.from_numpy(
                    np.repeat(mask_4[None, None, :, :], 2, axis=1)
                ).to(device)
                concat_mv = mv_next_tensor * block_mask + pred * (1 - block_mask)

                with torch.no_grad():
                    refined, _ = model_ref(torch.cat([concat_mv, block_mask[:, :1, :, :]], dim=1))
                    #refined = pred
                
                refined_np = refined[0].round().detach().cpu().numpy()
                mv_next_np = mv_next_tensor[0].detach().cpu().numpy()
                mask_4_ch = mask_4[None, :, :].astype(refined_np.dtype)
                out_mv = refined_np * (1 - mask_4_ch) + mv_next_np * mask_4_ch
                self.cache.update_mv(frame.frame_id + 1, np.transpose(out_mv, (1, 2, 0)))

                final_mv_tensor = refined[0].round()
            else:
                pred_np = pred[0].round().detach().cpu().numpy()
                self.cache.update_mv(frame.frame_id + 1, np.transpose(pred_np, (1, 2, 0)))
                mask_16 = None
                final_mv_tensor = pred[0].round()
            
            prev_y, u, v = _extract_yuv_planes(frame.prev_yuv, h, w)
            curr_y, _, _ = _extract_yuv_planes(frame.curr_yuv, h, w)
            
            self._run_warp_and_update_error(
                final_mv_tensor, prev_y, u, v, curr_y, frame.frame_id, mask_16
            )

        print(f"[LOSS] frame_id={frame.frame_id} age_ms={(time.monotonic() - frame.insert_ts) * 1000:.1f}")

    def clear_error_state(self):
        global YUV_GLOBAL, accumulated_error_maps_history
        YUV_GLOBAL = None
        accumulated_error_maps_history = {}
        self.cache.repair_buf = {}
        self.pending_refreshes.clear()


from jnd_mask import PatchMaskGenerator

app = FastAPI()
sender = MVSender()
sender.generator = PatchMaskGenerator(patch_size=16)
sender.cache = UnackedFrameCache(timeout_ms=100, on_loss=sender.on_loss)
sender.assembler = FrameAssembler(sender.cache)


@app.post("/infer_mv")
async def infer_mv(
    request: Request,
    width4: int = Header(..., alias="X-Width4"),
    height4: int = Header(..., alias="X-Height4"),
    frame_id: int = Header(..., alias="X-T"),
    dtype: str = Header("int16", alias="X-Dtype")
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
    is_complete: int = Header(..., alias="is_complete")
):
    data = await request.body()
    frame_id, is_idr, n = struct.unpack_from("<III", data, 0)
    offs = 12
    slice_ids = list(struct.unpack_from("<" + "H" * n, data, offs)) if n else []
    if frame_id % 60 == 0:
        sender.clear_error_state()
    if is_complete == 1:
        sender.cache.ack(frame_id)
        # Greedy approach: refresh was already committed in get_refresh_mask.
        # ACK confirms it succeeded -- just clean up the pending entry so
        # on_loss won't roll it back.
        sender.pending_refreshes.pop(frame_id, None)
    else:
        sender.cache.ack_slice(frame_id, slice_ids)
    if is_idr:
        sender.clear_error_state()
    return {"status": "acked processed"}


def _get_mask_sync(sender, frame_id, type1):
    """在线程池中执行的同步函数，可以安全使用 threading.Lock"""
    with YUV_LOCK:
        error_map = sender.error_tracking(sender.cache.snapshot(), frame_id, sender.generator)

        if error_map is None:
            return None

        curr_frame = sender.cache.get(frame_id - 1)
        if curr_frame is None:
            return None
        curr_yuv = curr_frame.curr_yuv
        h = curr_frame.meta["h"]
        w = curr_frame.meta["w"]
        y_size = w * h
        curr_y = np.frombuffer(curr_yuv[:y_size], dtype=np.uint8).reshape((h, w)).copy()

        mask = sender.get_refresh_mask(error_map, curr_y, frame_id - 1, type1, sender.generator)

        return mask


@app.get("/get_mask")
async def get_mask(
    request: Request,
    frame_id: int = Header(..., alias="X-T"),
    type: int = Header(..., alias="X-Type"),
):
    with sender.cache.pause_timer():
        loop = asyncio.get_event_loop()
        
        mask = await loop.run_in_executor(None, _get_mask_sync, sender, frame_id, type)

        if mask is None:
            return {"mask_t": None}

        content = mask.tobytes(order='C')
        headers = {
            "X-Height": str(mask.shape[0]),
            "X-Width": str(mask.shape[1]),
            "X-Dtype": "uint8"
        }
        return Response(content=content, media_type="application/octet-stream", headers=headers)


@app.post("/slice_first_mb")
async def get_slices_first_mb(
    request: Request,
    width: int = Header(..., alias="X-Width"),
    height: int = Header(..., alias="X-Height"),
    slice_num: int = Header(..., alias="X-slice_num"),
):
    data = await request.body()
    if len(data) % 2 != 0:
        return {"ok": False, "err": "bad body size"}

    refresh_masks.clear()
    addrs = list(struct.unpack("!" + "H" * (len(data) // 2), data))

    try:
        async with sender.SLICE_MASKS_LOCK:
            sender.SLICE_MASKS.clear()
            sender.build_and_save_slice_masks(width, height, addrs)
    except Exception as e:
        return {"ok": False, "err": str(e)}

    return {
        "ok": True,
        "slice_cnt_header": int(slice_num),
        "slice_addrs": addrs
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

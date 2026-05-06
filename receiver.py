import numpy as np
from fastapi import FastAPI, Request, Header
from pydantic import BaseModel
import uvicorn
import torch
import time

from skimage.measure import block_reduce
from numba import njit, prange
import matplotlib.pyplot as plt
import os
import random
import torch.nn.functional as F
import re
import cv2
from typing import Optional, Dict
from frame import warp_prev_frame_yuv420_with_block_mv_nobatch, read_yuv420_frame, save_warped_yuv420_tuple_to_png
from torchvision.utils import save_image
from yuv_block_mask import block_reduce_mse, build_mask, save_mask_blk_bin, block_reduce_sum_abs, block_majority_downsample, block_mask_upsample, block_reduce_sum_abs_torch
from PIL import Image
from models.block_predictor_lite import LightMVPredictor
from models.mv_refine_dcn import MVRefineNet_DCN


@njit
def fill_mv_single_frame(mv, missing_val):
    H, W, _ = mv.shape
    block_size = 4

    for y in range(0, H, block_size):
        for x in range(0, W, block_size):
            block = mv[y:y+block_size, x:x+block_size]
            if np.all(block[:, :, 0] == missing_val):
                continue

            if block[2,2,0] == missing_val:
                if block[0,2,0] == missing_val and block[2,0,0] == missing_val:
                    block[2,2] = block[0,0]
                elif block[0,2,0] == missing_val:
                    block[2,2] = block[2,0]
                elif block[2,0,0] == missing_val:
                    block[2,2] = block[0,2]
                else:
                    block[2,2] = block[0,0]

            if block[0,2,0] == missing_val:
                block[0,2] = block[0,0]
            if block[2,0,0] == missing_val:
                block[2,0] = block[0,0]

            for i in range(0, block_size, 2):
                for j in range(0, block_size, 2):
                    sub = block[i:i+2, j:j+2]
                    if sub[1,1,0] == missing_val:
                        if sub[0,1,0] != missing_val:
                            sub[1,1] = sub[0,1]
                        elif sub[1,0,0] != missing_val:
                            sub[1,1] = sub[1,0]
                        else:
                            sub[1,1] = sub[0,0]
                    if sub[0,1,0] == missing_val:
                        sub[0,1] = sub[0,0]
                    if sub[1,0,0] == missing_val:
                        sub[1,0] = sub[0,0]


torch.cuda.empty_cache()

device = torch.device('cuda')
ckpt_path = '/home/jinxirun/workspace/mv_predictor/Vimeo_Blcok_prediction_200.pth'

model = LightMVPredictor()
model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)

model.to(device)
model.eval()

dummy = torch.zeros(1, 2, 64, 64).to(device)
with torch.no_grad():
    _ = model(dummy)

model_ref = MVRefineNet_DCN()
ckpt_path = '/home/jinxirun/workspace/mv_predictor/Vimeo_ec_mv_comp_epoch_50.pth'

model_ref.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)

model_ref.to(device)


def _mask_to_gpu_up4_inv(mask_np, device):
    mask_t = torch.from_numpy(mask_np).to(device=device, dtype=torch.float32)
    mask_up = mask_t.repeat_interleave(4, dim=0).repeat_interleave(4, dim=1)
    mask_inv = 1.0 - mask_up
    return mask_inv.unsqueeze(0).unsqueeze(0)


from torch.cuda.amp import autocast
from fastapi.responses import Response


class MVReceiver:
    def __init__(self):
        self.raw_mv_cache: Dict[int, np.ndarray] = {}
        self.pred_mv_cache: Dict[int, np.ndarray] = {}
        self.MASK: np.ndarray = np.array([])
        self.mv16_cache = {}
        self.mv8_cache = {}
        self.dense_mv_cache = {}
        self._index = 0

    def replace_missing_mv(self, mv16: np.ndarray, mv8: np.ndarray, sentinel: int = 999):
        if mv16.ndim != 3 or mv16.shape[-1] != 2:
            raise ValueError(f"mv16 形状应为 (H, W, 2)，收到 {mv16.shape}")

        mv16_int16 = mv16.astype(np.int16, copy=False)
        missing_mask = (mv16_int16[..., 0] == sentinel) & (mv16_int16[..., 1] == sentinel)
        flat_missing_idx = np.flatnonzero(missing_mask.ravel(order="C"))
        placeholders = flat_missing_idx.size

        mv8 = np.asarray(mv8)
        if mv8.ndim == 1:
            if mv8.size % 2 != 0:
                raise ValueError("mv8 为一维数组时长度必须为偶数（成对的 dx, dy）。")
            mv8 = mv8.reshape(-1, 2)

        if mv8.shape[1] != 2:
            raise ValueError(f"mv8 第二维必须是 2，收到 {mv8.shape}")

        used = min(placeholders, mv8.shape[0])
        H, W, _ = mv16_int16.shape
        ys = flat_missing_idx[:used] // W
        xs = flat_missing_idx[:used] % W

        mv16_filled = mv16_int16.copy()
        mv16_filled = mv16_filled >> 2
        mv16_filled[missing_mask] = 0

        self.dense_mv_cache[self._index] = mv16_filled
        if (self._index - 5) in self.dense_mv_cache:
            del self.dense_mv_cache[self._index - 5]

        self._index = self._index + 1
        return mv16_filled, {
            "placeholders": int(placeholders),
            "used": int(used),
            "extra_mv8": int(max(0, mv8.shape[0] - used)),
        }

    def update_mask(self, mask: np.ndarray):
        self.MASK = mask

    def get_mask(self) -> np.ndarray:
        return self.MASK

    def cleanup_old_cache(self, t: int, keep_count: int = 2):
        old_key = t - keep_count
        if old_key in self.raw_mv_cache:
            del self.raw_mv_cache[old_key]

    def _run_timed(self, label, fn):
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        starter.record()
        result = fn()
        ender.record()
        torch.cuda.synchronize()
        print(f"{label} ms:", starter.elapsed_time(ender))
        return result

    def mv_infer(self, t: int):
        print(f"Predicting MV for index {t}...")

        mv = self.raw_mv_cache[t-1].astype(np.float32)
        input_mv = torch.from_numpy(mv.transpose(2, 0, 1)).unsqueeze(0).to(device)
        start_time = time.time()
        with torch.no_grad():
            pred = model(input_mv)
        end_time = time.time()
        print(f"mv_infer time: {end_time - start_time:.4f} seconds")

        pred_mv2 = pred[0].detach().cpu()
        pred_mv2_hw2 = pred_mv2.permute(1, 2, 0).contiguous()
        pred_mv_int16 = pred_mv2_hw2.round().numpy().astype(np.int16)
        self.pred_mv_cache[t] = pred_mv_int16

        pred_mv_int16 = pred_mv_int16 << 2
        height, width, channels = pred_mv_int16.shape

        byte_data = pred_mv_int16.tobytes()
        headers = {
            'X-Height': str(height),
            'X-Width': str(width),
            'X-Channels': str(channels)
        }
        return Response(content=byte_data, media_type="application/octet-stream", headers=headers)

    def mv_refine(self, t: int):
        if self.MASK.size == 0 or self.MASK.min() == 1:
            return Response(content=b"", media_type="application/octet-stream")

        print(f"Refining MV for index {t}...")

        MASK = self.MASK.repeat(4, axis=0).repeat(4, axis=1)
        MASK = 1 - MASK

        raw_mv = self.raw_mv_cache[t].astype(np.float32)
        pred_mv = self.pred_mv_cache[t].astype(np.float32)

        mv = raw_mv * (1 - MASK[..., None]) + pred_mv * MASK[..., None]

        input_mv = torch.from_numpy(mv.transpose(2, 0, 1)).unsqueeze(0).to(device)

        mask_tensor = torch.from_numpy(MASK).to(device)
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

        start_time = time.time()
        with torch.no_grad():
            refined, _ = model_ref(torch.cat([input_mv, mask_tensor], dim=1))
        end_time = time.time()
        print(f"Model refinement time: {end_time - start_time:.4f} seconds")

        pred_mv2 = refined[0].detach().cpu()
        pred_mv2_hw2 = pred_mv2.permute(1, 2, 0).contiguous()

        pred_mv_int16 = pred_mv2_hw2.round().numpy().astype(np.int16)
        pred_mv_int16 = pred_mv_int16 * MASK[..., None] + self.raw_mv_cache[t] * (1 - MASK[..., None])

        pred_mv_int16 = pred_mv_int16 << 2

        self.raw_mv_cache[t] = pred_mv_int16

        height, width, channels = pred_mv_int16.shape
        byte_data = pred_mv_int16.tobytes()

        headers = {
            'X-Height': str(height),
            'X-Width': str(width),
            'X-Channels': str(channels)
        }
        return Response(content=byte_data, media_type="application/octet-stream", headers=headers)

    def mv_predict_refine(self, t: int):
        print(f"Predicting MV for index {t}...")
        start_time = time.time()

        prev_mv_f32 = self.raw_mv_cache[t - 1].astype(np.float32)
        input_mv_tensor = torch.from_numpy(prev_mv_f32.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = self._run_timed("model_pred", lambda: model(input_mv_tensor))
        pred_mv_tensor = pred[0] if isinstance(pred, (list, tuple)) else pred

        print(f"Refining MV for index {t}...")

        mask_inv_tensor = _mask_to_gpu_up4_inv(self.MASK, device)
        #mask_np = mask_inv_tensor.squeeze().cpu().numpy()
        #mask_img = Image.fromarray((mask_np * 255).astype(np.uint8))
        #mask_img.save(f"frame_{t}_{mask_np.shape[1]}x{mask_np.shape[0]}_mask.png")

        raw_mv_i16 = torch.from_numpy(self.raw_mv_cache[t]).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.int16)
        raw_mv_f32 = raw_mv_i16.to(torch.float32)

        mixed_mv = raw_mv_f32 * (1.0 - mask_inv_tensor) + pred_mv_tensor * mask_inv_tensor
        #mixed_mv_np = mixed_mv.squeeze(0).permute(1, 2, 0).cpu().numpy()
        #mixed_mv_np.tofile(f"frame_{t}_{mixed_mv_np.shape[0]}x{mixed_mv_np.shape[1]}_mixed.mv")

        with torch.inference_mode(), autocast(dtype=torch.float16):
            refined, _ = self._run_timed("model_ref", lambda: model_ref(torch.cat([mixed_mv, mask_inv_tensor], dim=1)))

        mask_bool2 = mask_inv_tensor.to(torch.bool).expand(-1, 2, -1, -1)
        refined_i16 = torch.round(refined).to(torch.int16)
        output_i16 = torch.where(mask_bool2, refined_i16, raw_mv_i16)
        output_hw2 = output_i16.squeeze(0).permute(1, 2, 0).contiguous()
        output_np = output_hw2.cpu().numpy()
        self.raw_mv_cache[t] = output_np
        height, width, channels = output_np.shape
        #output_np.tofile(f"frame_{t}_{height}x{width}.mv")

        np.left_shift(output_np, 2, out=output_np)
        return Response(
            content=output_np.tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Height": str(height),
                "X-Width": str(width),
                "X-Channels": str(channels),
            },
        )

    def handle_mv16(self, raw, height: int, width: int, t: int):
        mv16 = np.frombuffer(raw, dtype=np.int16).reshape((height, width, 2)).copy()

        fill_mv_single_frame(mv16, missing_val=999)

        sentinel = 999
        missing_mask = (mv16[..., 0] == sentinel) & (mv16[..., 1] == sentinel)

        mv16_filled = mv16.copy()
        np.right_shift(mv16_filled, 2, out=mv16_filled)
        mv16_filled[missing_mask] = 0

        self.raw_mv_cache[t] = mv16_filled
        self.cleanup_old_cache(t)

        return {"shape": mv16.shape}


app = FastAPI()
receiver = MVReceiver()


@app.post("/mv_predict")
def mv_infer(t: int = Header(..., alias="X-T")):
    return receiver.mv_infer(t)


@app.post("/mv_refine")
def mv_refine(t: int = Header(..., alias="X-T")):
    return receiver.mv_refine(t)


@app.post("/mv_predict_refine")
def mv_predict_refine(t: int = Header(..., alias="X-T")):
    return receiver.mv_predict_refine(t)


@app.post("/mv16")
async def mv16(
    request: Request,
    height: int = Header(..., alias="X-Height"),
    width: int = Header(..., alias="X-Width"),
    t: int = Header(..., alias="X-T"),
):
    raw = await request.body()
    return receiver.handle_mv16(raw, height, width, t)


@app.post("/mask16")
async def handle_mask(
    request: Request,
    height: int = Header(..., alias="X-Height"),
    width: int = Header(..., alias="X-Width"),
    t: int = Header(..., alias="X-T"),
):
    raw = await request.body()
    mask = np.frombuffer(raw, dtype=np.int16).reshape((height, width))
    receiver.update_mask(mask)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="warning")

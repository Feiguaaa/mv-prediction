import torch
#from models.mv_net import UNetConvLSTM
#from models.mv_interpolator import MVInterpolatorUNet, MVUniPredUNet, FusionUNet_V2
#from models.flexible_predictor import FlexibleMVPredictor
#from models.dualhead_prediction import PartitionAwareMVPredictor,post_process_to_aggregate_optimized,post_process_to_aggregate
from dataset.mv_dataset import MVDataset
from torch.utils.data import DataLoader
import os
import random
import torch.nn.functional as F
import numpy as np
import re
import time
from models.block_predictor import BlockMVPredictor
import cv2
from utils.eval_vimeo_datas import get_grain_maps, get_dense_mvs, get_partition_maps, visualize_and_save_partition_map, extract_resolution_from_filename
import shutil
from models.block_predictor_lite import LightMVPredictor
from models.frame_predictor import FrameRefiner

import matplotlib.pyplot as plt


from torchvision.transforms import ToPILImage
from torchvision import transforms

from models.mv_refine import MVRefineNet
from models.mv_dcn_refine import MVRefineNet_DCN
INTRA_CLASS_ID = 0
INTER16x16_CLASS_ID = 1
INTER8x8_CLASS_ID = 2
INTER4x4_CLASS_ID = 3
MISSING_VALUE = 999

def load_yuv420p(filename, width, height):
    frame_size = width * height * 3 // 2
    with open(filename, 'rb') as f:
        raw = np.frombuffer(f.read(frame_size), dtype=np.uint8)

    yuv = raw.reshape((height * 3 // 2, width)).copy()  # 复制以便修改 Y 分量

    # 手动拉伸 Y 分量：Y 值范围从 full-range 映射为 limited-range（OpenCV假设是 limited）
    yuv[:height, :] = np.clip((yuv[:height, :].astype(np.float32) * 235 / 255 + 16), 16, 235).astype(np.uint8)

    #rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
    return yuv

def yuv_to_tensor(filename, width, height):
    rgb = load_yuv420p(filename, width, height)  # (H, W, 3), np.uint8

    # 转换为 PyTorch Tensor
    transform = transforms.Compose([
        transforms.ToTensor(),  # 将 H×W×3 → 3×H×W，并自动归一化到 [0, 1]
    ])
    tensor = transform(rgb)  # shape: [3, H, W], dtype: torch.float32
    return tensor

to_pil = ToPILImage()
def test_Vimeo(model):
    test_folders = "/home/jinxirun/MV_DATASET"
    #os.makedirs(f"{folder}/INTERPOLATION_mv", exist_ok=True)
    #os.rmdir(os.path.join(test_folders, folder,"raw_mv"))
    for dirs in os.listdir(test_folders):
        print(dirs)
        for folder in os.listdir(os.path.join(test_folders, dirs)):

            #imgs_paths = os.path.join("/home/jinxirun/vimeo_septuplet/sequences", dirs, folder)

            folder = os.path.join(test_folders, dirs, folder)

            block_folder = os.path.join(folder, "pred_mv")
            # 如果文件夹已存在，则清空其内容
            if os.path.exists(block_folder):
                # 删除文件夹及其所有内容
                shutil.rmtree(block_folder)
            os.makedirs(f"{block_folder}", exist_ok=True)
            mv_paths = os.path.join(folder, 'raw_mv')

            dense_mvs = get_dense_mvs(mv_paths)

            #video_dir = os.path.join(folder,"raw_frame")
            #frames = []
            #files = sorted([f for f in os.listdir(video_dir) if f.endswith('.yuv')])
            #seq_paths = [os.path.join(video_dir, files[j]) for j in range(0, 1 + 6)]
            #for frame_path in seq_paths:
                #print(frame_path)
            #    h, w = extract_resolution_from_filename(frame_path)
            #    frame = yuv_to_tensor(frame_path, w*4, h*4)
            #    frames.append(frame)
            #frames = torch.stack(frames, dim=0)

            #grain_maps, dense_mvs = get_grain_maps(mv_paths, imgs_paths)
            input_mv_list = []
            max_len = 1
                
            for t in range(1, 6):
                input_mv = dense_mvs[t].unsqueeze(0).to(device)
                input_mv_list.append(input_mv)
                
                # Check if the list is longer than the max length
                #if len(input_mv_list) > max_len:
                    # If so, remove the oldest item (at the beginning of the list)
                    # input_mv_list.pop(0)
                    
                #stacked_input_mv = torch.cat(input_mv_list, dim=0)
                #stacked_input_mv = torch.flip(stacked_input_mv, dims=[0])
                #input_img = frames[t].unsqueeze(0).to(device)
                #input_grain_map = grain_maps[t].unsqueeze(0).to(device)
                start_time = time.time()
                output = model(input_mv)#,input_grain_map)
                #img_tensor = input_img[0].detach().cpu().clamp(0,1)
                #img_pil = to_pil(img_tensor)
                #img_pil.save(f"{folder}/PRED_FRAME/frame_{t+1:03d}_448x256.png")
                
                #output['mv_pixel_soft'][0] = output['mv_pixel_soft'][0]*(~output['soft_weight_sum'][0])
                pred_mv1_hw2 = output[0].round().cpu().permute(1, 2, 0).contiguous()  # shape -> (H, W, 2)
                pred_mv1_hw2.detach().numpy().astype(np.int16).tofile(f"{block_folder}/frame_{t+1:03d}_448x256.mv")
                #print(f"{block_folder}/frame_{t+1:03d}_448x256.mv")

                end_time = time.time()
                #print(f'{end_time-start_time}')

                #partition_map = torch.argmax(predicted_partition_logits, dim=1) # (N, H, W)
                #vis_output_path = os.path.join("/home/jinxirun/", f"{t}_partition.png")
                #visualize_and_save_partition_map( partition_map[0].cpu().numpy(), vis_output_path)
                #pred_mv1_hw2 = partition_map.permute(1, 2, 0).contiguous()  # shape -> (H, W, 2)
                #pred_mv1_hw2.numpy().astype(np.int16).tofile(f"{folder}/DUAL/frame_{t+2:03d}_448x256.mv")


from typing import Tuple, List, Optional, Union

def drop_row_slices_mv_batch(
    mv_t: torch.Tensor,                  # (B, 2, h, w)
    drop_ratio: Union[float, torch.Tensor, List[float]],  # 0.25 / 0.5 / 0.75 / 1.0 或每样本一个比例
    num_slices: int = 8,
    per_sample: bool = True,             # True: 每个样本独立随机丢失；False: 整批共用同一丢失模式
    seed: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    """
    按行将 (h) 分成 num_slices 个条带(slices)，按比例随机丢失若干整条带。
    丢失处 mv 置 0；返回 curr_mv, M_blk(1=丢失), 以及每个样本的丢失 slice 索引列表。

    mv_t:      (B, 2, h, w)
    drop_ratio: float 或 长度为 B 的列表/张量（每个样本单独设置 0.25/0.5/0.75/1.0）
    num_slices: 行方向切分的条带数量
    per_sample: 是否每个样本独立随机选择丢失的条带；若 False，则整批共享同一选择
    seed:       随机种子（可复现）
    """
    assert mv_t.ndim == 4 and mv_t.size(1) == 2, f"mv_t must be (B,2,h,w), got {mv_t.shape}"
    B, C, H, W = mv_t.shape
    device = mv_t.device

    # 统一 drop_ratio 为长度 B 的张量
    if isinstance(drop_ratio, float) or isinstance(drop_ratio, int):
        dr = torch.full((B,), float(drop_ratio))
    elif isinstance(drop_ratio, list):
        assert len(drop_ratio) == B, "drop_ratio list length must match batch size"
        dr = torch.tensor(drop_ratio, dtype=torch.float32)
    elif isinstance(drop_ratio, torch.Tensor):
        dr = drop_ratio.flatten().float()
        assert dr.numel() == B, "drop_ratio tensor length must match batch size"
    else:
        raise ValueError("Unsupported type for drop_ratio")
    # 约束在 (0, 1]；四舍五入到整数个 slices
    ks = (dr.clamp(min=1e-6, max=1.0) * num_slices).round().to(torch.int64)
    ks = torch.clamp(ks, 1, num_slices)

    # 均匀切分行范围（最后一些 slice 可多 1 行以吃掉余数）
    rows_per = H // num_slices
    extras   = H % num_slices  # 前 extras 个 slice 每个多 1 行
    slice_ranges = []
    start = 0
    for s in range(num_slices):
        h_s = rows_per + (1 if s < extras else 0)
        slice_ranges.append((start, start + h_s))  # [start, end)
        start += h_s
    # 防御：确保覆盖完整 [0, H)
    assert slice_ranges[0][0] == 0 and slice_ranges[-1][1] == H

    # 随机生成要丢的 slices
    g = torch.Generator(device='cpu')  # 用 CPU 生成下标即可
    if seed is not None:
        g.manual_seed(seed)

    lost_indices: List[List[int]] = []

    if per_sample:
        # 每个样本独立随机
        M_blk = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
        for b in range(B):
            perm = torch.randperm(num_slices, generator=g).tolist()
            lost = perm[: int(ks[b])]
            lost_indices.append(sorted(lost))
            for s in lost:
                r0, r1 = slice_ranges[s]
                M_blk[b, 0, r0:r1, :] = 1.0
    else:
        # 整个 batch 共用一组 lost slices；k 取整批的最大值（也可取最小/平均，看需求）
        k_global = int(ks.max().item())
        perm = torch.randperm(num_slices, generator=g).tolist()
        lost_global = perm[: k_global]
        lost_indices = [sorted(lost_global) for _ in range(B)]
        M_blk = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
        for s in lost_global:
            r0, r1 = slice_ranges[s]
            M_blk[:, 0, r0:r1, :] = 1.0

    # 丢失处置 0
    curr_mv = mv_t.clone()
    curr_mv[M_blk.expand_as(curr_mv) > 0.5] = 0.0

    return curr_mv, M_blk, lost_indices

from utils.ssim_loss import ms_ssim_masked,warp_with_mv,ssim_masked
from pytorch_msssim import ssim, ms_ssim

def test_refineNet(model, model_ref):
    test_folders = "/home/jinxirun/TEST_DATASET"
    #os.makedirs(f"{folder}/INTERPOLATION_mv", exist_ok=True)
    #os.rmdir(os.path.join(test_folders, folder,"raw_mv"))
    total_mssim = 0.0
    total_sssim = 0.0
    total_num = 0.0
    for dirs in os.listdir(test_folders):
        for folder in os.listdir(os.path.join(test_folders, dirs)):

            #imgs_paths = os.path.join("/home/jinxirun/vimeo_septuplet/sequences", dirs, folder)

            folder = os.path.join(test_folders, dirs, folder)
            print(folder)
            block_folder = os.path.join(folder, "BLOCK_RF")
            # 如果文件夹已存在，则清空其内容
            if os.path.exists(block_folder):
                # 删除文件夹及其所有内容
                shutil.rmtree(block_folder)
            os.makedirs(f"{block_folder}", exist_ok=True)
            mv_paths = os.path.join(folder, 'raw_mv')
            
            dense_mvs = get_dense_mvs(mv_paths)

            video_dir = os.path.join(folder,"raw_frame")
            frames = []
            files = sorted([f for f in os.listdir(video_dir) if f.endswith('.yuv')])
            seq_paths = [os.path.join(video_dir, files[j]) for j in range(0, 1 + 6)]
            for frame_path in seq_paths:
                h, w = extract_resolution_from_filename(frame_path)
                frame = yuv_to_tensor(frame_path, w*4, h*4)
                frames.append(frame)
            frames = torch.stack(frames, dim=0)

            test_dir = os.path.join(folder,"interpolation")
            test_frames = []
            files = sorted([f for f in os.listdir(test_dir) if f.endswith('.yuv')])
            seq_paths = [os.path.join(test_dir, files[j]) for j in range(0, 1 + 6)]
            for frame_path in seq_paths:
                h, w = extract_resolution_from_filename(frame_path)
                frame = yuv_to_tensor(frame_path, w*4, h*4)
                test_frames.append(frame)
            test_frames = torch.stack(test_frames, dim=0)

            for t in range(1, 6):
                #input_mv = dense_mvs[t].unsqueeze(0).to(device)

                #corrupted_mv = dense_mvs[t+1].unsqueeze(0).to(device)
                #input_img = frames[t].unsqueeze(0).to(device)
                test_img = test_frames[t+1].unsqueeze(0).to(device)
                raw_img = frames[t+1].unsqueeze(0).to(device)
                '''
                R_SET = torch.tensor([0.25, 0.50, 0.75], device=device)
                drop_ratio_vec = R_SET[torch.randint(0, len(R_SET), (1,), device=device)]

                curr_part, M_blk, lost_idx = drop_row_slices_mv_batch(
                    mv_t=corrupted_mv,                        # (B,2,h,w)
                    drop_ratio=drop_ratio_vec,              # (B,)
                    num_slices=8,
                    per_sample=True,
                    seed=None                               # 非固定，保证“每步都随机”
                )
                
                '''
                #output = model(input_mv)
                #img_pil = to_pil(img_tensor)
                #img_pil.save(f"{folder}/PRED_FRAME/frame_{t+1:03d}_448x256.png")
                
                #pred_mv = output[0].round()
                #input_mv = pred_mv * M_blk + curr_part * (1-M_blk)
                #start_time = time.time()
                #refined_mv, _ = model_ref(torch.cat([input_mv, M_blk], dim=1))
                #refined_mv = refined_mv * M_blk +  curr_part * (1-M_blk)
                #end_time = time.time()
                #print(f'{end_time-start_time}')
                #img_warp = warp_with_mv(input_img, output)  # [B,C,H,W]
                mssim = ms_ssim(test_img[:, :1, ...], raw_img[:, :1, ...], data_range=1.0)
                sssim = ssim(test_img[:, :1, ...], raw_img[:, :1, ...], data_range=1.0)
                #mssim = ms_ssim_masked(img_warp, test_img, M_blk)
                #sssim = ssim_masked(img_warp, test_img, M_blk)
                total_mssim += mssim.item()
                total_sssim += sssim.item()
                total_num += 1

                #pred_mv1_hw2 = output[0].round().cpu().permute(1, 2, 0).contiguous()  # shape -> (H, W, 2)
                #pred_mv1_hw2.detach().numpy().astype(np.int16).tofile(f"{folder}/BLOCK_RF/frame_{t+1:03d}_448x256.mv")
                #img_pil = to_pil(img_tensor)
                #img_pil.save(f"{folder}/PRED_FRAME/frame_{t+1:03d}_448x256.png")
                
    print(total_mssim/total_num)
    print(total_sssim/total_num)
    
print(torch.cuda.is_available())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
from tqdm import tqdm
from thop import profile, clever_format

import lpips
loss_fn_alex = lpips.LPIPS(net='alex').to(device)
features = {}
def register_hook(name, module):
    def hook(m, inp, out):
        features[name] = out.detach().cpu()
    module.register_forward_hook(hook)



import torch

import torch
from typing import Optional
import torch
from typing import Optional

def extrapolate_and_splat_mv_torch(
    mv_b: torch.Tensor,          # [B,2,H,W]
    alpha: float = 1.0,
    mv_in_pixels: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    if mv_b.ndim != 4 or mv_b.shape[1] != 2:
        raise ValueError("mv_b must have shape (B, 2, H, W)")

    B, _, H, W = mv_b.shape
    device = mv_b.device
    mv_dtype = mv_b.dtype if mv_b.is_floating_point() else torch.float32

    mv_b = mv_b.to(mv_dtype)

    # pixels -> block units
    mv_b_blk = mv_b / 4.0 if mv_in_pixels else mv_b

    # invert + extrapolate
    mv_blk = alpha * (-mv_b_blk)  # [B,2,H,W] in block units

    mv_hw2 = mv_blk.permute(0, 2, 3, 1).contiguous()  # [B,H,W,2]
    u = mv_hw2[..., 0]
    v = mv_hw2[..., 1]

    # block coordinate grid
    i = torch.arange(H, device=device, dtype=mv_hw2.dtype).view(1, H, 1).expand(B, H, W)
    j = torch.arange(W, device=device, dtype=mv_hw2.dtype).view(1, 1, W).expand(B, H, W)

    x0 = j + u
    x1 = j + 1.0 + u
    y0 = i + v
    y1 = i + 1.0 + v

    q0 = torch.floor(x0).to(torch.int64)
    q1 = torch.floor(x1 - eps).to(torch.int64)
    p0 = torch.floor(y0).to(torch.int64)
    p1 = torch.floor(y1 - eps).to(torch.int64)

    def inter_len(a0, a1, b0, b1):
        return (torch.minimum(a1, b1) - torch.maximum(a0, b0)).clamp(min=0.0)

    q0f = q0.to(mv_hw2.dtype); q1f = q1.to(mv_hw2.dtype)
    p0f = p0.to(mv_hw2.dtype); p1f = p1.to(mv_hw2.dtype)

    wx0 = inter_len(x0, x1, q0f, q0f + 1.0)
    wx1 = inter_len(x0, x1, q1f, q1f + 1.0)
    wy0 = inter_len(y0, y1, p0f, p0f + 1.0)
    wy1 = inter_len(y0, y1, p1f, p1f + 1.0)

    mq1 = (q1 != q0)
    mp1 = (p1 != p0)

    HW = H * W
    sum_mv = torch.zeros((B, HW, 2), device=device, dtype=mv_hw2.dtype)
    wsum = torch.zeros((B, HW), device=device, dtype=mv_hw2.dtype)

    mv_flat = mv_hw2.view(B, HW, 2)

    def splat(p_idx: torch.Tensor, q_idx: torch.Tensor, a: torch.Tensor, valid_extra: Optional[torch.Tensor] = None):
        # validity (for weight), but IMPORTANT: index must be valid regardless
        valid = (a > 0)
        valid = valid & (p_idx >= 0) & (p_idx < H) & (q_idx >= 0) & (q_idx < W)
        if valid_extra is not None:
            valid = valid & valid_extra

        lin = (p_idx * W + q_idx)  # may be invalid
        # make index always safe for scatter_add_
        lin_safe = torch.where(valid, lin, torch.zeros_like(lin))
        lin_flat = lin_safe.view(B, -1)  # [B,HW]

        a_flat = (a * valid.to(a.dtype)).view(B, -1)  # invalid => 0

        wsum.scatter_add_(dim=1, index=lin_flat, src=a_flat)

        weighted_mv = mv_flat * a_flat.unsqueeze(-1)
        sum_mv.scatter_add_(
            dim=1,
            index=lin_flat.unsqueeze(-1).expand(-1, -1, 2),
            src=weighted_mv
        )

    a00 = wx0 * wy0
    a01 = wx1 * wy0
    a10 = wx0 * wy1
    a11 = wx1 * wy1

    splat(p0, q0, a00, None)
    splat(p0, q1, a01, mq1)
    splat(p1, q0, a10, mp1)
    splat(p1, q1, a11, mp1 & mq1)

    sum_mv_hw2 = sum_mv.view(B, H, W, 2)
    wsum_hw = wsum.view(B, H, W)

    mask = (wsum_hw > 0)
    mv_out_hw2 = mv_hw2.clone()
    mv_out_hw2[mask] = sum_mv_hw2[mask] / wsum_hw[mask].unsqueeze(-1)

    mv_out = mv_out_hw2.permute(0, 3, 1, 2).contiguous()

    # convert back to pixels if needed
    if mv_in_pixels:
        return mv_out * -4.0
    return mv_out * -1.0

from dataset.val_dataset import VimeoValDataset,DavisValDataset,TestValDataset
def test_Vimeo_RGB(model, model_refine, model_abl_refine, loss):
    val_dataset = DavisValDataset()
    val_data = DataLoader(val_dataset, batch_size=1, pin_memory=True, num_workers=1)

    enc = model.enc  # LightMVPredictor 实例里的 encoder
    register_hook("conv1", enc.conv1)
    register_hook("conv2", enc.conv2)
    register_hook("out",   enc.out)

    with torch.no_grad():
        lpips_score_mine, msssim_score_mine, ssim_score_mine = np.zeros(1), np.zeros(1), np.zeros(1)
        ref_lpips_score_mine, ref_msssim_score_mine, ref_ssim_score_mine = np.zeros(1), np.zeros(1), np.zeros(1)
        abl_ref_lpips_score_mine, abl_ref_msssim_score_mine, abl_ref_ssim_score_mine = np.zeros(1), np.zeros(1), np.zeros(1)
        wopred_lpips_score_mine, wopred_msssim_score_mine, wopred_ssim_score_mine = np.zeros(1), np.zeros(1), np.zeros(1)
        num = val_data.__len__()

        total_imgs = 0
        print("Dataset Length:", num)
        for i, data in tqdm(enumerate(val_data), desc="Processing", total=num):
            imgs_gpu, mvs, data_name = data

            #parts = data_name[0].split("-")
            #folder = os.path.join(parts[0], "pred_mv")
            #os.makedirs(f"{folder}", exist_ok=True)

            imgs_gpu = imgs_gpu.to(device, non_blocking=True) / 255.
            mvs = mvs.to(device, non_blocking=True)

            prev_mv = mvs[:,0,...]

            st = time.time()
            hmve_mv = mvs[:,1,...]# extrapolate_and_splat_mv_torch(prev_mv)
            et = time.time()

            #print(f"time for frame: {et - st:.4f} seconds")
            curr_mv = mvs[:,1,...]

            B, N, C, H, W = imgs_gpu.shape

            R_SET = torch.tensor([loss], device=device)
            drop_ratio_vec = R_SET[torch.randint(0, len(R_SET), (B,), device=device)]

            curr_part, M_blk, lost_idx = drop_row_slices_mv_batch(
                mv_t=curr_mv,                        # (B,2,h,w)
                drop_ratio=drop_ratio_vec,              # (B,)
                num_slices=8,
                per_sample=True,
                seed=1234                               # 非固定，保证“每步都随机”
            )

            #macs, params = profile(model, inputs=(prev_mv, ))
            #macs, params = clever_format([macs, params], "%.3f")
            #print("FLOPs(MACs):", macs)
            #print("Params:", params)
            

            with torch.no_grad():
                pred_mv = model(prev_mv)
            
            '''fm1 = features["conv1"][0]   # [C, H, W]
            fm2 = features["conv2"][0]   # [2C, H/2, W/2]
            fm_out = features["out"][0]  # [C, H, W]

            for i in range(8):
                fm_i = fm1[i].cpu().numpy()
                fm_i = (fm_i - fm_i.min()) / (fm_i.max() - fm_i.min())

                plt.subplot(2, 4, i+1)
                plt.imshow(fm_i, cmap='inferno')
                plt.axis("off")

            plt.savefig("feature_fm1_map.png")
            plt.close()

            for i in range(8):
                fm_i = fm2[i].cpu().numpy()
                fm_i = (fm_i - fm_i.min()) / (fm_i.max() - fm_i.min())

                plt.subplot(2, 4, i+1)
                plt.imshow(fm_i, cmap='inferno')
                plt.axis("off")

            plt.savefig("feature_fm2_map.png")
            plt.close()

            for i in range(8):
                fm_i = fm_out[i].cpu().numpy()
                fm_i = (fm_i - fm_i.min()) / (fm_i.max() - fm_i.min())

                #plt.subplot(2, 4, i+1)
                #plt.imshow(fm_i, cmap='inferno')
                #plt.axis("off")


            plt.savefig("feature_fmout_map.png")
            plt.close()'''

            starter = torch.cuda.Event(enable_timing=True)
            ender   = torch.cuda.Event(enable_timing=True)
            gt, pred = imgs_gpu[:,1,...], warp_with_mv(imgs_gpu[:,0,...], pred_mv)

            input_mv = pred_mv * M_blk + curr_mv * (1-M_blk)

            #macs, params = profile(model_refine, inputs=(torch.cat([input_mv, M_blk], dim=1), ))
            #macs, params = clever_format([macs, params], "%.3f")
            #print("FLOPs(MACs):", macs)
            #print("Params:", params)
            #starter.record()
            refined_mv, _ = model_refine(torch.cat([input_mv, M_blk], dim=1))
            #ender.record()
            #torch.cuda.synchronize()
            #print("model_pred ms:", starter.elapsed_time(ender))

            refined_mv = refined_mv * M_blk +  curr_mv* (1-M_blk)
            refine_pred = warp_with_mv(imgs_gpu[:,0,...], refined_mv)  # [B,C,H,W]

            #pred_mv1_hw2 = pred_mv[0].round().cpu().permute(1, 2, 0).contiguous()  # shape -> (H, W, 2)
            #pred_mv1_hw2.detach().numpy().astype(np.int16).tofile(f"./mv/frame_{i+1:03d}_1280x720.mv")

            ablation_input_mv = pred_mv * M_blk + curr_mv * (1-M_blk)
            ablation_refined_mv, _ = model_abl_refine(torch.cat([ablation_input_mv, M_blk], dim=1))
            ablation_refined_mv = ablation_refined_mv * M_blk +  curr_mv * (1-M_blk)
            ablation_refine_pred = warp_with_mv(imgs_gpu[:,0,...], hmve_mv)  # [B,C,H,W]

            M_blk = F.interpolate(M_blk, scale_factor=4, mode='nearest')
            M_blk = M_blk[:, :, :H, :W]


            pred = gt * (1-M_blk) + pred * M_blk
            refine_pred = gt * (1-M_blk) + refine_pred * M_blk
            ablation_refine_pred = gt * (1-M_blk) + ablation_refine_pred * M_blk
            wo_pred = gt * (1-M_blk) + imgs_gpu[:,0,...] * M_blk

            ssim_val = ssim( gt, pred, data_range=1.0, size_average=False) # return (N,)
            ms_ssim_val = ms_ssim( gt, pred, data_range=1.0, size_average=False ) #(N,)
            x, y = ((gt-0.5)*2.0).clone(), ((pred-0.5)*2.0).clone()
            lpips_val = loss_fn_alex(x, y)
            lpips_score_mine[0] += lpips_val.sum().item()
            ssim_score_mine[0] += ssim_val.sum().item()
            msssim_score_mine[0] += ms_ssim_val.sum().item()

            #print("w/o refine",ssim_val.sum().item())

            ssim_val = ssim( gt, refine_pred, data_range=1.0, size_average=False) # return (N,)
            ms_ssim_val = ms_ssim( gt, refine_pred, data_range=1.0, size_average=False ) #(N,)
            x, y = ((gt-0.5)*2.0).clone(), ((refine_pred-0.5)*2.0).clone()
            lpips_val = loss_fn_alex(x, y)
            ref_lpips_score_mine[0] += lpips_val.sum().item()
            ref_ssim_score_mine[0] += ssim_val.sum().item()
            ref_msssim_score_mine[0] += ms_ssim_val.sum().item()

            #print("w refine",ssim_val.sum().item())

            ssim_val = ssim( gt, ablation_refine_pred, data_range=1.0, size_average=False) # return (N,)
            ms_ssim_val = ms_ssim( gt, ablation_refine_pred, data_range=1.0, size_average=False ) #(N,)
            x, y = ((gt-0.5)*2.0).clone(), ((ablation_refine_pred-0.5)*2.0).clone()
            lpips_val = loss_fn_alex(x, y)
            abl_ref_lpips_score_mine[0] += lpips_val.sum().item()
            abl_ref_ssim_score_mine[0] += ssim_val.sum().item()
            abl_ref_msssim_score_mine[0] += ms_ssim_val.sum().item()

            #print("HMVE",ssim_val.sum().item())



            ssim_val = ssim( gt, wo_pred, data_range=1.0, size_average=False) # return (N,)
            ms_ssim_val = ms_ssim( gt, wo_pred, data_range=1.0, size_average=False ) #(N,)
            x, y = ((gt-0.5)*2.0).clone(), ((wo_pred-0.5)*2.0).clone()
            lpips_val = loss_fn_alex(x, y)
            wopred_lpips_score_mine[0] += lpips_val.sum().item()
            wopred_ssim_score_mine[0] += ssim_val.sum().item()
            wopred_msssim_score_mine[0] += ms_ssim_val.sum().item()

            #print("w/o pred",ssim_val.sum().item())

            total_imgs += B

        ssim_score_mine, msssim_score_mine, lpips_score_mine = ssim_score_mine/total_imgs, msssim_score_mine/total_imgs, lpips_score_mine/total_imgs
        ref_ssim_score_mine, ref_msssim_score_mine, ref_lpips_score_mine = ref_ssim_score_mine/total_imgs, ref_msssim_score_mine/total_imgs, ref_lpips_score_mine/total_imgs
        abl_ref_lpips_score_mine, abl_ref_msssim_score_mine, abl_ref_ssim_score_mine = abl_ref_lpips_score_mine/total_imgs, abl_ref_msssim_score_mine/total_imgs, abl_ref_ssim_score_mine/total_imgs
        wopred_ssim_score_mine, wopred_msssim_score_mine, wopred_lpips_score_mine = wopred_ssim_score_mine/total_imgs, wopred_msssim_score_mine/total_imgs, wopred_lpips_score_mine/total_imgs
        for i in range(1):
            #print('  ssim_%d     '%(i)+'%.4f'%(sum(ssim_score_mine[:(i+1)])/(i+1))+'  ms_ssim_%d     '%(i)+
            #'%.4f'%(sum(msssim_score_mine[:(i+1)])/(i+1))+'  lpips_%d     '%(i)+'%.4f'%(sum(lpips_score_mine[:(i+1)])/(i+1)))
            print('w/o refine  ssim_%d     '%(i)+'%.4f'%(sum(ssim_score_mine[:(i+1)])/(i+1))+'  ms_ssim_%d     '%(i)+
            '%.4f'%(sum(msssim_score_mine[:(i+1)])/(i+1))+'  lpips_%d     '%(i)+'%.4f'%(sum(lpips_score_mine[:(i+1)])/(i+1)))
            print('with refine  ssim_%d     '%(i)+'%.4f'%(sum(ref_ssim_score_mine[:(i+1)])/(i+1))+'  ms_ssim_%d     '%(i)+
            '%.4f'%(sum(ref_msssim_score_mine[:(i+1)])/(i+1))+'  lpips_%d     '%(i)+'%.4f'%(sum(ref_lpips_score_mine[:(i+1)])/(i+1)))
            print('ablation refine  ssim_%d     '%(i)+'%.4f'%(sum(abl_ref_ssim_score_mine[:(i+1)])/(i+1))+'  ms_ssim_%d     '%(i)+
            '%.4f'%(sum(abl_ref_msssim_score_mine[:(i+1)])/(i+1))+'  lpips_%d     '%(i)+'%.4f'%(sum(abl_ref_lpips_score_mine[:(i+1)])/(i+1)))
            print('w/o pred  ssim_%d     '%(i)+'%.4f'%(sum(wopred_ssim_score_mine[:(i+1)])/(i+1))+'  ms_ssim_%d     '%(i)+
            '%.4f'%(sum(wopred_msssim_score_mine[:(i+1)])/(i+1))+'  lpips_%d     '%(i)+'%.4f'%(sum(wopred_lpips_score_mine[:(i+1)])/(i+1)))
 

    '''
    # 打开并读取 sep_trainlist.txt 文件
    with open('/home/jinxirun/vimeo_septuplet/sep_trainlist.txt', 'r') as file:
        # 读取每一行
        folders = file.readlines()

    folders = [folder.strip() for folder in folders]
    for directory in folders:
        imgs_path = os.path.join("/home/jinxirun/vimeo_septuplet/sequences", directory)
        imgs = sorted([f for f in os.listdir(imgs_path) if f.endswith('.png')])
        seq_paths = [os.path.join(imgs_path, imgs[j]) for j in range(0, 7)]

        for i in range(1,6):
            with torch.no_grad():
                img_0 = cv2.imread(seq_paths[i-1])
                img_1 = cv2.imread(seq_paths[i])
                if img_0 is None or img_1 is None:
                    raise Exception("Images not found.")
                img_0 = img_0.transpose(2, 0, 1).astype('float32')
                img_1 = img_1.transpose(2, 0, 1).astype('float32')
                img = torch.cat([torch.tensor(img_0),torch.tensor(img_1)], dim=0)
                img = img.unsqueeze(0).unsqueeze(0).to(device, non_blocking=True) # NCHW
                img = img.to(device, non_blocking=True) / 255.
                #pred = model.eval(img, 'single_test') # 1CHW
    '''



from models.predictor import MultiFrameResidualPredictor

if __name__ == '__main__':
    
    
    ckpt_path_ofnet = '/home/jinxirun/mv_predictor/checkpoints/OFNET_Vimeo_200.pth'
    ckpt_path_interpolation = '/home/jinxirun/mv_predictor/checkpoints/Vimeo_interpolator_epoch120.pth'
    ckpt_path_uni = '/home/jinxirun/mv_predictor/checkpoints/Vimeo_uni_pred_epoch_100.pth'
    ckpt = '/home/jinxirun/mv_predictor/checkpoints_Lite/Vimeo_Blcok_prediction_200.pth'
    '''
    model1 = UNetConvLSTM(in_channels=2, out_channels=2)
    model2 = MVInterpolatorUNet(in_channels=4, out_channels=2)

    
    model = FusionUNet_V2(in_channels=4, out_channels=2)
    model.load_state_dict(torch.load(ckpt, map_location=device)['model_state_dict'])
    model.to(device)
    
    model = PartitionAwareMVPredictor(in_channels=6, num_unified_classes=4)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device)
    '''


    
    model = LightMVPredictor()
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device)




    ckpt_ref = '/home/jinxirun/mv_predictor/checkpoints_ec/Vimeo_ec_mv_comp_epoch_70.pth'
    model_refine = MVRefineNet_DCN()
    model_refine.load_state_dict(torch.load(ckpt_ref, map_location=device), strict=False)
    model_refine.to(device)

    ckpt_ref = '/home/jinxirun/mv_predictor/checkpoints_ablation/Vimeo_ec_mv_comp_epoch_50.pth'
    model_abl_refine = MVRefineNet_DCN()
    model_abl_refine.load_state_dict(torch.load(ckpt_ref, map_location=device), strict=False)
    model_abl_refine.to(device)
    

    test_Vimeo(model)
    #test_refineNet(model, model_refine)
    #loss_arr = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]
    #loss_arr = [0.5]
    #for loss in loss_arr:
    #    print(f"processing loss ",loss)
    #    test_Vimeo_RGB(model, model_refine,model_abl_refine,loss)



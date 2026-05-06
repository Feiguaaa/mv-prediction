import os
import numpy as np
import torch
from torch.utils.data import Dataset
import re
import glob
#import cv2
from torchvision import transforms

def extract_resolution_from_filename(filename):
    match = re.search(r"(\d+)[xX](\d+)", filename)
    if match:
        width = int(match.group(1))
        height = int(match.group(2))
        return int(height/4), int(width/4)
    else:
        raise ValueError(f"Cannot extract resolution from filename: {filename}")

def load_yuv420p(filename, width, height):
    frame_size = width * height * 3 // 2
    with open(filename, 'rb') as f:
        raw = np.frombuffer(f.read(frame_size), dtype=np.uint8)

    yuv = raw.reshape((height * 3 // 2, width)).copy()  # 复制以便修改 Y 分量

    # 手动拉伸 Y 分量：Y 值范围从 full-range 映射为 limited-range（OpenCV假设是 limited）
    yuv[:height, :] = np.clip((yuv[:height, :].astype(np.float32) * 235 / 255 + 16), 16, 235).astype(np.uint8)

    rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
    return rgb

def yuv_to_tensor(filename, width, height):
    rgb = load_yuv420p(filename, width, height)  # (H, W, 3), np.uint8

    # 转换为 PyTorch Tensor
    transform = transforms.Compose([
        transforms.ToTensor(),  # 将 H×W×3 → 3×H×W，并自动归一化到 [0, 1]
    ])
    tensor = transform(rgb)  # shape: [3, H, W], dtype: torch.float32
    return tensor

from typing import Tuple, Iterator, List, Optional
def yuv420_frame_size(w: int, h: int) -> int:
    """每帧字节数：Y(HW) + U(HW/4) + V(HW/4) = 1.5*HW"""
    return (w * h * 3) // 2

def yuv420_to_rgb_torch(
    Y: torch.Tensor, U: torch.Tensor, V: torch.Tensor,
    color_range: str = "tv",      # "tv"=有限(16..235/240)，"full"=全(0..255)
    standard: str = "bt601",      # "bt601" | "bt709"
    upsample: str = "bilinear"    # "bilinear" | "nearest"
) -> torch.Tensor:
    """
    输入:
      Y: [H,W]；U: [H/2,W/2]；V: [H/2,W/2]，float（0..255）
    输出:
      RGB: [3,H,W]，float，范围约 0..1（已 clamp）
    """
    assert Y.dim()==2 and U.shape[0]*2==Y.shape[0] and U.shape[1]*2==Y.shape[1]
    device = Y.device
    dtype  = Y.dtype
    H, W = Y.shape

    # 上采样 U,V → [1,1,H,W]
    U_up = F.interpolate(U.view(1,1,H//2,W//2), scale_factor=2, mode=upsample, align_corners=False)
    V_up = F.interpolate(V.view(1,1,H//2,W//2), scale_factor=2, mode=upsample, align_corners=False)
    Y = Y.view(1,1,H,W)

    if color_range.lower() == "tv":      # 有限范围
        C = (Y - 16.0).clamp(min=0.0)
        D = U_up - 128.0
        E = V_up - 128.0
        if standard.lower() == "bt709":
            # BT.709 limited
            R = 1.164384 * C + 1.792741 * E
            G = 1.164384 * C - 0.213249 * D - 0.532909 * E
            B = 1.164384 * C + 2.112402 * D
        else:
            # BT.601 limited
            R = 1.164383 * C + 1.596027 * E
            G = 1.164383 * C - 0.391762 * D - 0.812968 * E
            B = 1.164383 * C + 2.017232 * D
    else:                                 # 全范围
        Yf = Y
        D = U_up - 128.0
        E = V_up - 128.0
        if standard.lower() == "bt709":
            # 常用 JPEG full-range 依然沿用 601 系数也常见；这里给出 601 full 的经典式
            R = Yf + 1.5748 * E
            G = Yf - 0.1873 * D - 0.4681 * E
            B = Yf + 1.8556 * D
        else:
            # BT.601 full
            R = Yf + 1.4020 * E
            G = Yf - 0.344136 * D - 0.714136 * E
            B = Yf + 1.7720 * D

    # 拼接与缩放到 0..1
    rgb = torch.cat([R, G, B], dim=1) / 255.0
    rgb = rgb.clamp(0.0, 1.0).squeeze(0)  # [3,H,W]
    return rgb.to(dtype)


# ---------- 读取单帧 ----------
def read_yuv420_frame(
    path: str, w: int, h: int,
    device: Optional[torch.device] = None,
    color_range: str = "tv",
    standard: str = "bt601",
    upsample: str = "bilinear"
) -> torch.Tensor:
    """
    读取第 idx 帧（0-based）为 RGB [3,H,W]，范围 0..1
    """
    fs = yuv420_frame_size(w, h)
    with open(path, "rb") as f:
        #f.seek(off, os.SEEK_SET)
        
        y = np.fromfile(f, count=w*h, dtype=np.uint8)
        u = np.fromfile(f, count=(w//2)*(h//2), dtype=np.uint8)
        v = np.fromfile(f, count=(w//2)*(h//2), dtype=np.uint8)

    if y.size != w*h or u.size != (w//2)*(h//2) or v.size != (w//2)*(h//2):
        raise EOFError(f"请求的帧 {idx} 超出文件范围")

    Y = torch.from_numpy(y.reshape(h, w)).float()
    U = torch.from_numpy(u.reshape(h//2, w//2)).float()
    V = torch.from_numpy(v.reshape(h//2, w//2)).float()
    if device is not None:
        Y = Y.to(device); U = U.to(device); V = V.to(device)

    return yuv420_to_rgb_torch(Y, U, V, color_range=color_range, standard=standard, upsample=upsample)

from PIL import Image
import torchvision.transforms.functional as TF
import torch

def read_png_as_tensor(frame_path: str, device=None) -> torch.Tensor:
    """
    读取一张 PNG → [3,H,W]，float32，0..1，RGB 顺序
    """
    img = Image.open(frame_path).convert("RGB")  # 确保是 RGB 三通道
    tensor = TF.to_tensor(img)                  # [3,H,W]，float32，0..1
    if device is not None:
        tensor = tensor.to(device, non_blocking=True)
    return tensor

class MVDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, video_list, sequence_length=6):
        super().__init__()
        self.root_dir = root_dir
        self.sequence_length = sequence_length
        self.samples = []

        for video in video_list:
            video_dir = os.path.join(root_dir, video,"mv")
            files = sorted([f for f in os.listdir(video_dir) if f.endswith('.mv')])
            if len(files) < sequence_length:
                continue
            for gop_start_idx in range(1, len(files), 30):
                end = gop_start_idx + 30 - 6
                if gop_start_idx + 30 - 6 > len(files):
                    end = len(files)
                    if (end - gop_start_idx < 6):
                        continue
                for i in range(gop_start_idx, end, 1):
                    seq_paths = [os.path.join(video_dir, files[j]) for j in range(i, i + sequence_length)]
                    self.samples.append((video, seq_paths))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video, mv_seq_paths = self.samples[idx]
        mv_frames = []
        intra_pred_frames = []

        for mv_path in mv_seq_paths:
            # 读取mv
            mv = np.fromfile(mv_path, dtype=np.int16)
            h, w = extract_resolution_from_filename(mv_path)
            mv = mv.reshape((h, w, 2))

            mv[(mv[..., 0] == 999), 0] = 0
            mv[(mv[..., 1] == 999), 1] = 0

            mv = mv >> 2
            mv = mv.astype(np.float32)

            #mv = mv.astype(np.float32)
            mv = np.transpose(mv, (2, 0, 1))
            mv_frames.append(torch.from_numpy(mv))

        mv_frames = torch.stack(mv_frames, dim=0)
        return mv_frames

import torch.nn.functional as F
class MVDataset_Vimeo(torch.utils.data.Dataset):
    def __init__(self, root_dir, video_lists, sequence_length=6):
        super().__init__()
        self.root_dir = root_dir
        self.sequence_length = sequence_length
        self.pred_mv = []
        self.dense_mv = []
        self.raw_frame = []

        img_dir = "/home/jinxirun/vimeo_septuplet/sequences"

        for video_list in video_lists:
            for video in video_list:
                video_dir = os.path.join(root_dir, video,"mv")
                files = sorted([f for f in os.listdir(video_dir) if f.endswith('.mv')])
                seq_paths = [os.path.join(video_dir, files[j]) for j in range(1, 1 + sequence_length)]
                self.dense_mv.append((video, seq_paths))

                video_dir = os.path.join(root_dir, video,"pred_mv")
                files = sorted([f for f in os.listdir(video_dir) if f.endswith('.mv')])
                seq_paths = [os.path.join(video_dir, files[j]) for j in range(0, sequence_length-1)]
                self.pred_mv.append((video, seq_paths))
                
                video_dir = os.path.join(root_dir, video,"raw_frame")

                video_dir = os.path.join(img_dir, video)
                files = sorted([f for f in os.listdir(video_dir) if f.endswith('.png')])
                seq_paths = [os.path.join(video_dir, files[j]) for j in range(1, 1 + sequence_length)]
                self.raw_frame.append((video, seq_paths))
                

    def __len__(self):
        return len(self.dense_mv)

    def __getitem__(self, idx):
        video, dense_mv_seq_paths = self.dense_mv[idx]
        video, pred_mv_seq_paths = self.pred_mv[idx]
        video, raw_frame_seq_paths = self.raw_frame[idx]

        mv_frames = []
        pred_mvs = []
        raw_frames = []
        
        for mv_path in dense_mv_seq_paths:
            mv = np.fromfile(mv_path, dtype=np.int16)
            h, w = extract_resolution_from_filename(mv_path)
            mv = mv.reshape((h, w, 2))

            mv[(mv[..., 0] == 999), 0] = 0
            mv[(mv[..., 1] == 999), 1] = 0
            mv = mv >> 2
            mv = mv.astype(np.float32)

            mv = np.transpose(mv, (2, 0, 1))
            mv_frames.append(torch.from_numpy(mv))

        for mv_path in pred_mv_seq_paths:
            mv = np.fromfile(mv_path, dtype=np.int16)
            h, w = extract_resolution_from_filename(mv_path)
            mv = mv.reshape((h, w, 2))

            mv = mv.astype(np.float32)
            mv = np.transpose(mv, (2, 0, 1))
            pred_mvs.append(torch.from_numpy(mv))
        
        
        h, w = 256, 448
        for frame_path in raw_frame_seq_paths:
            #frame = read_yuv420_frame(frame_path, w, h)
            frame = read_png_as_tensor(frame_path)
            raw_frames.append(frame)

        mv_frames = torch.stack(mv_frames, dim=0)
        pred_mvs = torch.stack(pred_mvs, dim=0)
        raw_frames = torch.stack(raw_frames, dim=0)

        return {'mv':mv_frames,'pred_mvs':pred_mvs, 'raw_frames':raw_frames}

class MVDataset_Vimeo_optimized(Dataset):
    """优化后的 YUV+MV 加载 Dataset，利用 memmap 和预处理缓存"""
    def __init__(self, root_dir, video_lists, sequence_length=6):
        super().__init__()
        self.root_dir = root_dir
        self.seq_len = sequence_length
        self.to_tensor = transforms.ToTensor()
        self.entries = []  # 每项: (mv_paths, frame_paths, (h_mv, w_mv))

        for video_list in video_lists:
            for video in video_list:
                mv_dir    = os.path.join(root_dir, video, "mv")
                frame_dir = os.path.join(root_dir, video, "raw_frame")
                mv_files    = sorted(f for f in os.listdir(mv_dir)    if f.endswith('.mv'))
                frame_files = sorted(f for f in os.listdir(frame_dir) if f.endswith('.yuv'))

                mv_paths    = [os.path.join(mv_dir,    mv_files[i])    for i in range(1, 1+self.seq_len)]
                frame_paths = [os.path.join(frame_dir, frame_files[i]) for i in range(1, 1+self.seq_len)]

                h_mv, w_mv = extract_resolution_from_filename(mv_paths[0])
                self.entries.append((mv_paths, frame_paths, (h_mv, w_mv)))

    def __len__(self):
        return len(self.entries)

    def _load_mv(self, path, h, w):
        # 使用 memmap，减少内存峰值
        mv = np.memmap(path, dtype=np.int16, mode='r').reshape(h, w, 2)
        # 将特殊值 999 置零，然后位移、转 float32
        mv = np.where(mv == 999, 0, mv)
        mv = (mv >> 2).astype(np.float32)
        # HWC -> CHW -> Tensor
        return torch.from_numpy(mv.transpose(2, 0, 1))

    def _load_yuv(self, path, h, w):
        # YUV420p: Y size = h*w, U&V = h/2 * w/2 each
        buf = np.memmap(path, dtype=np.uint8, mode='r')
        y_size  = h * w
        uv_size = (h//2) * (w//2)
        y = buf[:y_size].reshape(h, w)
        u = buf[y_size : y_size+uv_size].reshape(h//2, w//2)
        v = buf[y_size+uv_size : y_size+2*uv_size].reshape(h//2, w//2)
        # 上采样 U,V 到 Y 分辨率
        uv = cv2.resize(np.stack([u, v], axis=-1), (w, h), interpolation=cv2.INTER_LINEAR)
        yuv = np.concatenate([y[..., None], uv], axis=-1)
        rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        return self.to_tensor(rgb)

    def __getitem__(self, idx):
        mv_paths, frame_paths, (h_mv, w_mv) = self.entries[idx]
        # MV 分辨率为 h_mv x w_mv，对应原始帧尺寸 h_mv*4 x w_mv*4
        mv_tensors    = [self._load_mv(p, h_mv, w_mv) for p in mv_paths]
        frame_tensors = [self._load_yuv(p, h_mv*4, w_mv*4) for p in frame_paths]
        mv_seq        = torch.stack(mv_tensors,    dim=0)
        frame_seq     = torch.stack(frame_tensors, dim=0)
        return {'mv': mv_seq, 'frame': frame_seq}

class PreprocessedDataset(torch.utils.data.Dataset):
    def __init__(self, preprocessed_dir):
        self.preprocessed_dir = preprocessed_dir
        
        # 构建递归搜索模式，查找所有 .pt 文件
        search_pattern = os.path.join(preprocessed_dir, '**', '*.pt')
        
        # 一行代码找到所有文件并进行全局排序
        self.file_paths = sorted(glob.glob(search_pattern, recursive=True))
        
        if not self.file_paths:
            raise RuntimeError(f"No .pt files found in {preprocessed_dir} or its subdirectories. Did you run the preprocessing script?")

        print(f"Found {len(self.file_paths)} preprocessed samples in '{preprocessed_dir}'.")

    def __len__(self):
        """返回数据集中样本的总数。"""
        return len(self.file_paths)

    def __getitem__(self, idx):
        """
        加载并返回一个预处理好的样本。
        这个操作非常快，因为它只是从磁盘加载一个文件。
        """
        file_path = self.file_paths[idx]
        
        # torch.load 是加载 PyTorch 保存的文件的标准方法
        data = torch.load(file_path)
        data['mv'] = data['mv']
        return data

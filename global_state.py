# global_state.py
from dataclasses import dataclass
from typing import Optional,Dict
import numpy as np
import threading
import torch
@dataclass
class YUVFrame:
    error_y: torch.float32  # (H, W) uint8
    error_u: torch.float32  # (H/2, W/2) uint8
    error_v: torch.float32  # (H/2, W/2) uint8
    error_frame_idx: int



# 存放丢失帧的error map
accumulated_error_maps_history: Dict[int, YUVFrame] = {}
# 存放刷新帧的refresh mask
refresh_masks: Dict[int, np.ndarray ] = {}
# 当前errro map 以及其位置frame idx
YUV_GLOBAL: Optional[YUVFrame] = None
YUV_LOCK = threading.Lock()

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

# --- 辅助函数和模块 ---

def warp_mv(data_field_to_warp, motion_vector):
    """
    Warps a data field using a motion vector. This remains a key component.
    """
    N, C, H, W = data_field_to_warp.shape
    xx = torch.arange(0, W, device=data_field_to_warp.device).view(1, -1).repeat(H, 1)
    yy = torch.arange(0, H, device=data_field_to_warp.device).view(-1, 1).repeat(1, W)
    grid = torch.stack([xx, yy], dim=0).float().unsqueeze(0).repeat(N, 1, 1, 1)
    sampling_grid = grid + motion_vector
    sampling_grid[:, 0, :, :] = 2 * (sampling_grid[:, 0, :, :] / (W - 1)) - 1
    sampling_grid[:, 1, :, :] = 2 * (sampling_grid[:, 1, :, :] / (H - 1)) - 1
    sampling_grid = sampling_grid.permute(0, 2, 3, 1)
    warped_field = F.grid_sample(
        data_field_to_warp, 
        sampling_grid, 
        mode='bilinear', 
        padding_mode='border', 
        align_corners=False
    )
    return warped_field

class ConvGRUCell(nn.Module):
    """
    A Convolutional GRU cell. The core component for processing sequences.
    """
    def __init__(self, input_dim, hidden_dim, kernel_size):
        super(ConvGRUCell, self).__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2
        
        self.conv_gates = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=padding)
        self.conv_can = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding)

    def forward(self, x, h_prev):
        # x: (N, C_in, H, W), h_prev: (N, C_hid, H, W)
        combined = torch.cat([x, h_prev], dim=1)
        
        gates = self.conv_gates(combined)
        reset_gate, update_gate = torch.split(gates, self.hidden_dim, dim=1)
        
        reset_gate = torch.sigmoid(reset_gate)
        update_gate = torch.sigmoid(update_gate)
        
        combined_can = torch.cat([x, reset_gate * h_prev], dim=1)
        candidate = self.conv_can(combined_can)
        candidate = torch.tanh(candidate)
        
        h_next = (1 - update_gate) * h_prev + update_gate * candidate
        return h_next

# --- 主模型 ---

class FlexibleMVPredictor(nn.Module):
    """
    A flexible predictor that handles variable-length history (1-5 frames)
    and can perform both extrapolation and interpolation.
    """
    def __init__(self, mv_channels=2, hidden_dim=32):
        super(FlexibleMVPredictor, self).__init__()
        
        # A small CNN to extract initial features from each MV frame
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(mv_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # The core recurrent cell
        self.gru_cell = ConvGRUCell(input_dim=16, hidden_dim=hidden_dim, kernel_size=3)
        
        # Prediction head to decode the final state into a flow field
        # Input channels depend on whether future flow is available
        self.prediction_head_interp = nn.Conv2d(hidden_dim + 16, 2, kernel_size=3, padding=1) # With future
        self.prediction_head_extrap = nn.Conv2d(hidden_dim, 2, kernel_size=3, padding=1)     # Without future
        self.hidden_dim = hidden_dim

    def forward(self, past_mvs: List[torch.Tensor], future_mv: Optional[torch.Tensor] = None):
        #if not past_mvs:
        #    raise ValueError("Input `past_mvs` list cannot be empty.")
            
        batch_size, _, H, W = past_mvs[0].shape
        device = past_mvs[0].device
        
        # 1. Initialize hidden state for the GRU
        h_prev = torch.zeros(batch_size, self.hidden_dim, H, W, device=device)
        
        # 2. Process the historical MV sequence
        for mv in past_mvs:
            features = self.feature_extractor(mv)
            h_prev = self.gru_cell(features, h_prev)
            
        # At this point, h_prev is the summary of all history
        
        # 3. Choose prediction mode: Interpolation or Extrapolation
        if future_mv is not None:
            # INTERPOLATION MODE (using future info)
            most_recent_past_mv = past_mvs[-1]
            warped_future_mv = warp_mv(future_mv, most_recent_past_mv)
            future_features = self.feature_extractor(warped_future_mv)
            
            # Combine history summary with aligned future info
            combined_features = torch.cat([h_prev, future_features], dim=1)
            #PAST:predicted_mv = self.prediction_head_interp(combined_features)
            raw_prediction = self.prediction_head_interp(combined_features)
        else:
            # EXTRAPOLATION MODE (using only history)
            # Directly predict from the history summary
            #PAST:predicted_mv = self.prediction_head_extrap(h_prev)
            raw_prediction = self.prediction_head_extrap(h_prev)
            
        #PAST:return predicted_mv
        base_mv = past_mvs[-1]
        final_prediction = base_mv + raw_prediction # raw_prediction现在代表了学习到的残差
        
        return final_prediction

'''
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    BATCH_SIZE, H, W = 2, 64, 64
    
    # Initialize the flexible model
    model = FlexibleMVPredictor().to(device)
    model.eval()

    # --- SCENARIO 1: Interpolation with 3 historical frames ---
    print("\n--- 场景 1: 插值模式 (使用3帧历史 + 1帧未来) ---")
    history_mvs_3 = [torch.randn(BATCH_SIZE, 2, H, W).to(device) for _ in range(3)]
    future_mv_1 = torch.randn(BATCH_SIZE, 2, H, W).to(device)
    
    with torch.no_grad():
        prediction_1 = model(past_mvs=history_mvs_3, future_mv=future_mv_1)
    print(f"输入 {len(history_mvs_3)} 帧历史, 输出形状: {prediction_1.shape}")

    # --- SCENARIO 2: Extrapolation with 1 historical frame ---
    print("\n--- 场景 2: 外插模式 (仅使用1帧历史) ---")
    history_mvs_1 = [torch.randn(BATCH_SIZE, 2, H, W).to(device)] # Only one frame
    
    with torch.no_grad():
        prediction_2 = model(past_mvs=history_mvs_1, future_mv=None) # No future_mv
    print(f"输入 {len(history_mvs_1)} 帧历史, 输出形状: {prediction_2.shape}")
    
    # --- SCENARIO 3: Interpolation with 5 historical frames ---
    print("\n--- 场景 3: 插值模式 (使用5帧历史 + 1帧未来) ---")
    history_mvs_5 = [torch.randn(BATCH_SIZE, 2, H, W).to(device) for _ in range(5)]
    future_mv_5 = torch.randn(BATCH_SIZE, 2, H, W).to(device)

    with torch.no_grad():
        prediction_3 = model(past_mvs=history_mvs_5, future_mv=future_mv_5)
    print(f"输入 {len(history_mvs_5)} 帧历史, 输出形状: {prediction_3.shape}")
'''
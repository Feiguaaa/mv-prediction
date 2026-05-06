import torch.nn.functional as F
import torch
#from pytorch_msssim import ssim as compute_ssim
#from torchvision.models import vgg16
import torch.nn as nn
import math

def flow_loss(pred_seq, gt_seq): 
    assert len(pred_seq) == len(gt_seq)

    total_loss = None
    total_valid = 0

    for pred, gt in zip(pred_seq, gt_seq):
        diff = (pred - gt).float()
        l2_sq = (diff ** 2).sum(dim=0)       # [H, W]
        loss = l2_sq.sum()                   # scalar tensor

        if total_loss is None:
            total_loss = loss
        else:
            total_loss = total_loss + loss  # 保持计算图

        total_valid += l2_sq.numel()         # numel 是 int，不影响

    return total_loss, float(total_valid)    # 返回 Tensor + float

def custom_partition_loss(predicted_logits, gt_partition_map):
    """
    一个自定义的、功能与nn.CrossEntropyLoss相同的分割损失函数。

    Args:
        predicted_logits (torch.Tensor): 
            模型输出的原始logits。
            形状: (N, num_classes, H, W)
        gt_partition_map (torch.Tensor): 
            真实的分割图标签，其值代表类别索引。
            形状: (N, H, W), 数据类型: torch.long

    Returns:
        torch.Tensor: 计算出的标量损失值。
    """
    # 确保标签是Long类型
    gt_partition_map = gt_partition_map.long()

    # 1. 对Logits应用LogSoftmax，得到对数概率
    #    dim=1表示在类别通道上进行操作
    log_probs = F.log_softmax(predicted_logits, dim=1)

    # 2. 使用gather函数，根据真实的标签图来收集每个像素点对应的正确类别的对数概率
    #    首先，我们需要将gt_partition_map的形状从(N, H, W)变为(N, 1, H, W)以匹配gather的要求
    gt_map_expanded = gt_partition_map.unsqueeze(1)
    
    # gather会沿着dim=1（类别通道），根据gt_map_expanded中的索引，
    # 从log_probs中取出相应的值。
    gathered_log_probs = torch.gather(log_probs, dim=1, index=gt_map_expanded)

    # 3. 计算负对数似然损失
    #    我们对所有收集到的对数概率取负数，然后计算平均值。
    #    squeeze(1)是为了移除之前为了gather而添加的通道维度。
    loss = -gathered_log_probs.squeeze(1).mean()

    return loss

def pred_loss(pred_seq, gt_seq):
    assert len(pred_seq) == len(gt_seq)
    total_loss = 0.0
    total_valid = 0.0

    for pred, gt in zip(pred_seq, gt_seq):
        # pred: (B, 12, H, W)
        # gt: (B, 1, H, W) → squeeze → (B, H, W)

        gt_int = gt.squeeze(1).long()  # (B, H, W)
        gt_label = gt_int + 1  # map [-1,11] → [0,12]

        # mask where gt is valid
        valid_mask = (gt_label >= 0) & (gt_label <= 12)  # (B, H, W)

        # case1: gt == 0 (-1), pred ≠ 0 → 惩罚预测非 -1 的行为
        pred_class = pred.argmax(dim=1)  # (B, H, W)
        case1_mask = (gt_label == 0) & (pred_class != 0)
        loss_case1 = case1_mask.float() * 100.0
        valid_case1 = case1_mask.sum()

        # case2: gt ≠ 0, pred == 0 → 惩罚错误预测为 -1
        case2_mask = (gt_label != 0) & (pred_class == 0)
        loss_case2 = case2_mask.float() * 100.0
        valid_case2 = case2_mask.sum()

        # case3: 正常交叉熵，仅在有效区域上计算
        if valid_mask.any():
            ce_loss = F.cross_entropy(
                pred, 
                gt_label, 
                reduction='none'  # 得到 (B, H, W)
            )
            ce_loss = ce_loss * valid_mask.float()
            loss_case3 = ce_loss
            valid_case3 = valid_mask.sum()
        else:
            loss_case3 = torch.tensor(0.0, device=pred.device)
            valid_case3 = torch.tensor(0.0, device=pred.device)

        total_loss += loss_case1.sum() + loss_case2.sum() + loss_case3.sum()
        total_valid += valid_case1 + valid_case2 + valid_case3

    return total_loss , total_valid

def vfr_loss(output, target, next_frame=None, mv_to_next=None):
    l1 = F.l1_loss(output, target)
    ssim_loss = 1 - compute_ssim(output, target, data_range=1.0, size_average=True)
    p_loss = perceptual_loss_fn(output, target)

    if next_frame is not None and mv_to_next is not None:
        warped_pred = warp(output, mv_to_next)
        temporal = F.l1_loss(warped_pred, next_frame)
    else:
        temporal = 0.0

    return l1 + ssim_loss + 0.1 * p_loss + 0.2 * temporal

def mv_loss(pred_mv, gt_mv, valid_mask=None):
    """
    pred_mv, gt_mv: [B, 2, H, W]
    valid_mask:     [B, 1, H, W] or [B, H, W] (optional)
    """
    loss = F.smooth_l1_loss(pred_mv, gt_mv, reduction='none')  # [B, 2, H, W]
    loss = loss.sum(dim=1)  # [B, H, W]，对 dx/dy 求和
    
    if valid_mask is not None:
        #valid_mask = ~valid_mask
        if valid_mask.dim() == 3:
            valid_mask = valid_mask.unsqueeze(1)
        loss = loss * valid_mask.squeeze(1)  # mask 掉无效区域
        return loss.sum() / (valid_mask.sum() + 1e-6)
    else:
        return loss.mean()
    
def edge_aware_mv_loss(pred_mv, gt_mv, valid_mask=None):
    """
    结合了 Charbonnier Loss (鲁棒L1) 和 梯度 Loss (保持边缘)
    """
    # 1. 基础回归 Loss (Charbonnier Loss 通常比 Smooth L1 效果更好)
    epsilon = 1e-6
    diff = pred_mv - gt_mv
    # Charbonnier: sqrt(x^2 + eps^2)
    loss_content = torch.sqrt(diff**2 + epsilon**2).sum(dim=1)  # [B, H, W]

    # 2. 梯度 Loss (强迫模型学习运动边界)
    def gradient(x):
        # 简单的差分计算梯度
        h_x = x.size(-2)
        w_x = x.size(-1)
        # pad 保持尺寸一致
        x_right = F.pad(x, (0, 1, 0, 0))[:, :, :, 1:]
        x_bottom = F.pad(x, (0, 0, 0, 1))[:, :, 1:, :]
        dx = x_right - x
        dy = x_bottom - x
        return torch.abs(dx) + torch.abs(dy)

    grad_pred = gradient(pred_mv)
    grad_gt = gradient(gt_mv)
    loss_grad = torch.abs(grad_pred - grad_gt).sum(dim=1) # [B, H, W]

    # 3. 综合 Loss
    # alpha 调节权重，通常 content 占主导
    total_loss_map = loss_content + 0.5 * loss_grad

    if valid_mask is not None:
        if valid_mask.dim() == 3:
            valid_mask = valid_mask.unsqueeze(1)
        valid_mask = valid_mask.float() # 确保是 float
        # 你的逻辑是正确的：mask 掉无效区域
        masked_loss = total_loss_map * valid_mask.squeeze(1)
        return masked_loss.sum() / (valid_mask.sum() + 1e-6)
    else:
        return total_loss_map.mean()

def compute_loss(pred_mv, true_mv, refined, true_frame,
                 step, total_steps,
                 init_w=1.0, final_w=0.1):
    """
    混合损失：
      - mv_loss: SmoothL1
      - ssim_loss: 结构相似度
      - mv 权重随训练进度线性衰减
    """
    mv_loss   = F.smooth_l1_loss(pred_mv, true_mv)
    ssim_loss = 1 - compute_ssim(refined, true_frame,
                                 data_range=1.0, size_average=True)

    #mv_loss = mv_loss.sum(dim=1).mean()
    # 动态权重
    #alpha = step / total_steps
    #w_mv  = init_w * (1 - alpha) + final_w * alpha
    loss  = mv_loss + ssim_loss*10
    return loss, mv_loss, ssim_loss

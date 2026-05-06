# ddp_train.py (fixed)
import os
import sys
import torch
#torch.autograd.set_detect_anomaly(True)
#torch.backends.cudnn.enabled = False
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

# ----- import your modules (same as before) -----
from models.block_predictor_lite import LightMVPredictor
from dataset.mv_dataset import MVDataset_Vimeo
from models.mv_dcn_refine import MVRefineNet_DCN
from utils.ssim_loss import masked_ssim_loss, warp_with_mv,masked_l1_loss
from utils.loss import flow_loss, pred_loss,mv_loss

def drop_row_slices_mv_batch(
    mv_t: torch.Tensor,
    drop_ratio,
    num_slices: int = 8,
    per_sample: bool = True,
    seed: int = None,  # seed 若是 None，我们自动生成一个 deterministic seed
    epoch: int = 0,    # 你可以在调用时传入 epoch
    t_step: int = 0,   # 在训练内循环中传入 t
):
    """
    DDP-safe 随机版本：保证所有 rank 使用完全一致的随机序列。
    关键修复点：
    - 不再使用 CPU generator（会导致进程不同步）
    - seed 必须依赖于 epoch 和 t_step（否则每 iter 都一样）
    - generator 必须在 GPU 上创建
    """

    assert mv_t.ndim == 4 and mv_t.size(1) == 2
    B, C, H, W = mv_t.shape
    device = mv_t.device

    # ==== 1. 生成统一 seed（所有 rank 必须一致） ====
    # 如果外部没给 seed，则自动根据 epoch + t 来生成一个 deterministic seed
    if seed is None:
        # 所有 rank 运行这个表达式输出一致
        seed = epoch * 1000 + t_step

    # GPU generator（DDP 训练必须用 GPU generator）
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    # ==== 2. drop_ratio 转 tensor ====
    if isinstance(drop_ratio, (float, int)):
        dr = torch.full((B,), float(drop_ratio), device=device)
    elif isinstance(drop_ratio, list):
        dr = torch.tensor(drop_ratio, dtype=torch.float32, device=device)
    elif isinstance(drop_ratio, torch.Tensor):
        dr = drop_ratio.flatten().float().to(device)
    else:
        raise ValueError("Unsupported type for drop_ratio")

    ks = (dr.clamp(1e-6, 1.0) * num_slices).round().long()
    ks = torch.clamp(ks, 1, num_slices)

    # ==== 3. 分 slice ====
    rows_per = H // num_slices
    extras = H % num_slices
    slice_ranges = []
    start = 0
    for s in range(num_slices):
        h_s = rows_per + (1 if s < extras else 0)
        slice_ranges.append((start, start + h_s))
        start += h_s

    # ==== 4. 根据 generator 生成 DDP-safe 随机切片 ====
    lost_indices = []
    M_blk = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

    if per_sample:
        for b in range(B):
            perm = torch.randperm(num_slices, generator=g, device=device)
            lost = perm[: ks[b]].tolist()
            lost_indices.append(sorted(lost))
            for s in lost:
                r0, r1 = slice_ranges[s]
                M_blk[b, 0, r0:r1, :] = 1.0
    else:
        perm = torch.randperm(num_slices, generator=g, device=device)
        lost_global = perm[: ks.max()].tolist()
        lost_indices = [sorted(lost_global) for _ in range(B)]
        for s in lost_global:
            r0, r1 = slice_ranges[s]
            M_blk[:, 0, r0:r1, :] = 1.0

    # ==== 5. 构造结果 ====
    #curr_mv = mv_t.clone()
    #curr_mv[M_blk.expand_as(curr_mv) > 0.5] = 0.0
    curr_mv = mv_t * (1 - M_blk)


    return curr_mv, M_blk, lost_indices


# ------------- main -------------
def main():
    # must be set by torchrun
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # init process group
    dist.init_process_group(backend="nccl", init_method="env://")

    # ---- load pred_model inside each process and to correct device ----
    pred_model = LightMVPredictor()
    ckpt = '/home/jinxirun/mv_predictor/checkpoints_Lite/Vimeo_Blcok_prediction_200.pth'
    # map to cpu first then load to GPU device to avoid cross-process device issues
    map_location = {"cuda:0": f"cuda:{local_rank}"}  # if saved with cuda:0
    pred_state = torch.load(ckpt, map_location=torch.device('cpu'))
    pred_model.load_state_dict(pred_state)
    pred_model.to(device)
    pred_model.eval()  # predictor likely inference-only

    # ==== 1. 创建模型 ====
    model = MVRefineNet_DCN().to(device)
    model = DDP(model, device_ids=[local_rank])

    # ==== 2. 创建数据集 & sampler & dataloader ====
    train_root = '/home/jinxirun/MV_DATASET'
    train_videos = []
    for dir in os.listdir(train_root):
        train_clips = sorted([os.path.join(dir, f) for f in os.listdir(os.path.join(train_root, dir)) if os.path.isdir(os.path.join(train_root, dir))])
        train_videos.append(train_clips)

    dataset = MVDataset_Vimeo(train_root, video_lists=train_videos)
    sampler = DistributedSampler(dataset, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_size=4,
        sampler=sampler,        # IMPORTANT: use sampler, don't set shuffle=True
        num_workers=2,
        pin_memory=True,
        drop_last=True
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ---- metrics / counters initialization ----
    total_loss_sum = torch.tensor(0.0, device=device)
    batch_num = 0

    # ==== 3. Training Loop ====
    max_epochs = 100
    for epoch in range(max_epochs):
        print(f"start trainning epoch {epoch}")
        sampler.set_epoch(epoch)
        # reset epoch accumulators
        total_loss_sum = torch.tensor(0.0, device=device)
        batch_num = 0

        for batch in loader:
            # ---- move tensors in batch dict to device ----
            # assume dataset returns tensors in batch[k]
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
                else:
                    batch[k] = v  # keep non-tensor as is

            mv_seq = batch['mv'].permute(1, 0, 2, 3, 4).to(device)
            pred_mv_seq = batch['pred_mvs'].permute(1, 0, 2, 3, 4).to(device)
            img_seq = batch['raw_frames'].permute(1, 0, 2, 3, 4).to(device)

            T, B, _, h, w = mv_seq.shape

            # inner loop
            ssim_losses = []
            num_steps = 0
            for t in range(1, 6):
                #prev_mv = mv_seq[t-1]                   # [B,2,H,W]
                #with torch.no_grad():
                #    output = pred_model(prev_mv)       # pred model inference on device
                #    pred_mv = output.round()

                pred_mv = pred_mv_seq[t-1]
                R_SET = torch.tensor([0.25, 0.50, 0.75], device=device)
                drop_ratio_vec = R_SET[torch.randint(0, len(R_SET), (B,), device=device)]

                curr_part, M_blk, lost_idx = drop_row_slices_mv_batch(
                    mv_t=mv_seq[t],
                    drop_ratio=drop_ratio_vec,
                    num_slices=8,
                    per_sample=True,
                    seed=1234,
                    epoch=epoch,      # 必加
                    t_step=t          # 必加
                )


                input_mv = curr_part * (1 - M_blk) + pred_mv * M_blk

                refined_mv, _ = model(torch.cat([input_mv, M_blk], dim=1))

                img_prev = img_seq[t-1]
                img_curr = img_seq[t]

                img_warp = warp_with_mv(img_prev, refined_mv)

                #ssim_loss_t = masked_ssim_loss(img_warp, img_curr, M_blk, window_size=11, sigma=1.5)
                ssim_loss_t = masked_l1_loss(img_warp, img_curr, M_blk)
                #loss_sum = mv_loss(refined_mv, mv_seq[t],M_blk)
                ssim_losses.append(ssim_loss_t)
                print(ssim_loss_t)
                num_steps += 1

            loss_ssim = torch.stack(ssim_losses).mean() if num_steps > 0 else torch.tensor(0.0, device=device)

            optimizer.zero_grad()
            

            try:
                loss_ssim.backward()
            except Exception as e:
                # 打印异常和 stack trace，便于定位具体是哪行出问题
                import traceback, sys
                traceback.print_exc(file=sys.stdout)
                # 立刻 re-raise，以便 torchrun 收集
                raise
            optimizer.step()

            total_loss_sum += loss_ssim.detach()
            batch_num += 1

        # only rank 0 prints and checkpoints
        if dist.get_rank() == 0:
            avg_loss = (total_loss_sum / (batch_num + 1e-8)).item() if batch_num > 0 else 0.0
            print(f"[Epoch {epoch+1}] Avg SSIM Loss per frame: {avg_loss:.6f}")
            # save DDP.module state_dict
            torch.save(model.module.state_dict(), f"./cp_refine_n_blocks/Vimeo_refine_mv_loss_epoch_{epoch+1}.pth")

    # final save by rank0
    if dist.get_rank() == 0:
        torch.save(model.module.state_dict(), "./cp_refine_n_blocks/Vimeo_refine_mv_loss.pth")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()

import torch
from torch.utils.data import DataLoader
from models.block_predictor_lite import LightMVPredictor
from dataset.mv_dataset import MVDataset,MVDataset_Vimeo, PreprocessedDataset
from models.mv_dcn_refine import MVRefineNet_DCN
from utils.loss import flow_loss, pred_loss,mv_loss, edge_aware_mv_loss
import os
import random
#from sklearn.model_selection import train_test_split
import torch.nn as nn
import time

save_dir = "./checkpoints_params"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def train_block_predictor(model, dataloader, optimizer, device, num_epochs=300):
    _ensure_dir(save_dir)
    model.to(device)
    model.train()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )

    for epoch in range(num_epochs):
        if epoch % 10 == 0:
            torch.save(model.state_dict(), f"{save_dir}/Vimeo_wo_enc_{epoch}.pth")

        total_loss_sum = 0.0
        batch_num = 0

        for batch in dataloader:
            mv_seq = batch["mv"].permute(1, 0, 2, 3, 4).to(device)

            pred_seq = []
            gt_seq = []
            for t in range(1, 6):
                input_mv = mv_seq[t - 1]
                gt_seq.append(mv_seq[t])
                pred_seq.append(model(input_mv))

            if pred_seq:
                loss_sum = 0
                for i in range(len(pred_seq)):
                    loss_sum += mv_loss(pred_seq[i], gt_seq[i])

                loss_avg = loss_sum / len(pred_seq)
                total_loss_sum += loss_avg.item()
                batch_num += 1
                optimizer.zero_grad(set_to_none=True)
                loss_avg.backward()
                optimizer.step()

        avg_loss = total_loss_sum / max(batch_num, 1)
        print(f"[Epoch {epoch + 1}] Avg smooth l1 Loss per frame: {avg_loss:.6f}")
        scheduler.step(avg_loss)

def _build_train_videos(train_root: str):
    train_videos = []
    for dir_name in os.listdir(train_root):
        dir_path = os.path.join(train_root, dir_name)
        if not os.path.isdir(dir_path):
            continue
        train_clips = sorted(
            [
                os.path.join(dir_name, f)
                for f in os.listdir(dir_path)
                if os.path.isdir(os.path.join(dir_path, f))
            ]
        )
        train_videos.append(train_clips)
    return train_videos


def main():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    train_root = "/home/jinxirun/MV_DATASET"
    train_videos = _build_train_videos(train_root)
    train_dataset = MVDataset_Vimeo(train_root, video_lists=train_videos)
    train_loader = DataLoader(
        train_dataset, batch_size=4, shuffle=True, num_workers=1, drop_last=True
    )

    print(f"PyTorch Version: {torch.__version__}")
    print(f"PyTorch CUDA Version: {torch.version.cuda}")
    print(f"Is CUDA available: {torch.cuda.is_available()}")

    model = LightMVPredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train_block_predictor(model, train_loader, optimizer, device)
    torch.save(model.state_dict(), f"{save_dir}/Vimeo_wo_enc_300.pth")


if __name__ == "__main__":
    main()

import os
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from skimage.measure import block_reduce


def _sorted_files(root: str, suffix: str) -> list:
    files = []
    for name in os.listdir(root):
        if suffix and not name.endswith(suffix):
            continue
        path = os.path.join(root, name)
        if os.path.isfile(path):
            files.append(path)
    return sorted(files)

def extract_resolution_from_filename(filename):
    match = re.search(r"(\d+)[xX](\d+)", filename)
    if match:
        width = int(match.group(1))
        height = int(match.group(2))
        return int(height/4), int(width/4)
    else:
        raise ValueError(f"Cannot extract resolution from filename: {filename}")

INTRA_CLASS_ID = 0
INTER16x16_CLASS_ID = 1
INTER8x8_CLASS_ID = 2
INTER4x4_CLASS_ID = 3
MISSING_VALUE = 999
BLOCK_SIZE = 4
    
def visualize_and_save_partition_map(partition_map, output_path):
    """
    将分区图(partition_map)可视化并保存为四色图像。

    Args:
        partition_map (np.ndarray): 一个2D NumPy数组，值通常为0, 1, 2, 3。
                                    这是在np.kron执行前的低分辨率掩码聚合结果，
                                    或者是最终高分辨率的partition_map。
                                    函数会自动处理两种情况。
        output_path (str):          保存图像的文件路径 (例如 'visualization.png')。
    """
    if not isinstance(partition_map, np.ndarray):
        raise TypeError("Input partition_map must be a NumPy array.")

    # 定义每个分区ID和其对应的颜色与标签
    # 0: INTRA, 1: INTER 16x16, 2: INTER 8x8, 3: INTER 4x4
    colors = ['#808080', '#0000FF', '#00FF00', '#FF0000']  # 灰, 蓝, 绿, 红
    labels = {
        0: 'INTRA',
        1: 'INTER 16x16',
        2: 'INTER 8x8',
        3: 'INTER 4x4'
    }

    # 创建一个自定义的颜色映射 (Colormap)
    cmap = ListedColormap(colors)

    # 创建图像和坐标轴
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)

    # 使用imshow显示图像
    # interpolation='nearest'确保颜色块之间没有模糊的过渡，边缘清晰
    im = ax.imshow(partition_map, cmap=cmap, interpolation='nearest', vmin=0, vmax=len(colors)-1)

    # --- 创建一个清晰的图例 ---
    legend_patches = [Patch(color=colors[i], label=f'{labels[i]} (ID: {i})') for i in sorted(labels.keys())]
    ax.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)

    # 设置标题和轴标签
    ax.set_title('Partition Map Visualization', fontsize=16)
    ax.set_xlabel('Width (Points/Blocks)')
    ax.set_ylabel('Height (Points/Blocks)')

    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 保存图像
    # bbox_inches='tight' 会自动裁剪掉图像周围多余的白边
    plt.savefig(output_path, bbox_inches='tight')
    
    # 关闭图像以释放内存，在循环中调用时尤其重要
    plt.close(fig)

    print(f"Partition map visualization saved to: {output_path}")


BLOCK_16 = 16
BLOCK_8 = 8
BLOCK_4 = 4
def compute_block_granularity(mv_array, edge_map, motion_thresh=3, edge_thresh=50):
    H, W, _ = mv_array.shape
    H_orig, W_orig = H*4, W*4
    assert H % 4 == 0 and W % 4 == 0
    mv_array_up = cv2.resize(mv_array, (W_orig, H_orig), interpolation=cv2.INTER_LINEAR)

    # Step 1: 计算运动强度
    magnitude = np.linalg.norm(mv_array_up, axis=2)  # shape: [H, W]
    # 新建空数组
    threshold = magnitude.mean()  # ← 你可以调整这个值
    mask = magnitude >= threshold  # True 表示保留
    magnitude_norm = np.zeros_like(magnitude, dtype=np.uint8)

    selected = magnitude[mask]
    if selected.size > 0:
        # 手动归一化到 0~255
        selected_min = selected.min()
        selected_max = selected.max()
        if selected_max > selected_min:
            selected_norm = ((selected - selected_min) / (selected_max - selected_min)) * 255
        else:
            selected_norm = np.zeros_like(selected)
        magnitude_norm[mask] = selected_norm.astype(np.uint8)

    # Step 2: 处理边缘图（resize 到 MV 分辨率）
    if edge_map.shape != magnitude_norm.shape:
        edge_map = cv2.resize(edge_map, (W, H), interpolation=cv2.INTER_NEAREST)

    # Step 3: 初始化粒度图
    grain_map = np.full((H_orig, W_orig), 16, dtype=np.uint8)
    #grain_map = np.full((H, W), 16, dtype=np.uint8)
    # Step 4: 遍历每个 4×4 block（即 16×16像素区）
    for i in range(0, H_orig, BLOCK_16):
        for j in range(0, W_orig, BLOCK_16):
            mag_block = magnitude_norm[i:i+BLOCK_16, j:j+BLOCK_16]
            edge_block = edge_map[i:i+BLOCK_16, j:j+BLOCK_16]

            if np.all(mag_block < motion_thresh):# and np.all(edge_block < edge_thresh):
                continue  # 保持为 16
            else:
                grain_map[i:i+BLOCK_16, j:j+BLOCK_16] = 8  # 默认先细化到8

                for di in range(0, BLOCK_16, BLOCK_8):
                    for dj in range(0, BLOCK_16, BLOCK_8):
                        sub_mag = mag_block[di:di+BLOCK_8, dj:dj+BLOCK_8]
                        sub_edge = edge_block[di:di+BLOCK_8, dj:dj+BLOCK_8]

                        if np.any(sub_edge >= edge_thresh): #np.any(sub_mag >= motion_thresh) and 
                            #for ii in [0, BLOCK_4]:
                            #    for jj in [0, BLOCK_4]:
                            #        small_edge = sub_edge[ii:ii+BLOCK_4, jj:jj+BLOCK_4]
                            #        if np.any(small_edge >= edge_thresh):
                                        # 设置整个4x4区域为精细
                            #            grain_map[i+di+ii:i+di+ii+BLOCK_4, j+dj+jj:j+dj+jj+BLOCK_4] = 4
                            grain_map[i+di:i+di+BLOCK_8, j+dj:j+dj+BLOCK_8] = 4

    #grain_map = cv2.resize(grain_map, (W, H), interpolation=cv2.INTER_LINEAR)
    grain_map = block_reduce(grain_map, block_size=(4, 4), func=np.max)

    return grain_map

def get_single_partition_map(raw_mv_path):
    h, w = extract_resolution_from_filename(raw_mv_path)
    mv = np.fromfile(raw_mv_path, dtype=np.int16).reshape((h, w, 2))
    partition_map = np.full((h, w), INTRA_CLASS_ID, dtype=np.int32)
    mv_x = mv[..., 0]
    inter16_mask = (mv_x[0::BLOCK_SIZE, 2::BLOCK_SIZE] == MISSING_VALUE) & \
                (mv_x[2::BLOCK_SIZE, 0::BLOCK_SIZE] == MISSING_VALUE) & \
                (mv_x[2::BLOCK_SIZE, 2::BLOCK_SIZE] == MISSING_VALUE) & \
                (mv_x[0::BLOCK_SIZE, 0::BLOCK_SIZE] != MISSING_VALUE)
    # 2. 识别出所有不是16x16、也不是INTRA的宏块，这些是8x8或4x4的候选者
    is_not_intra_mask = np.any(
        mv_x.reshape(h // BLOCK_SIZE, BLOCK_SIZE, w // BLOCK_SIZE, BLOCK_SIZE) != MISSING_VALUE,
        axis=(1, 3)
    )
    candidates_mask = is_not_intra_mask & ~inter16_mask
    # 3. 关键修正：检查8x8像素区域(2x2点阵)的内部，判断其是否被细分为4x4
    #    这个逻辑直接来自于您原始代码的 for i...for j... 循环
    #    如果一个2x2点阵的(1,1),(0,1),(1,0)位置都为空，说明它是一个整体(8x8分区的一部分)
    #    反之，如果这些位置有数据，说明它被细分了(4x4分区的一部分)
    #    我们首先创建一个代表所有2x2点阵的掩码
    mask_11 = (mv_x[1::2, 1::2] == MISSING_VALUE) # 检查所有(i+1, j+1)位置
    mask_01 = (mv_x[0::2, 1::2] == MISSING_VALUE) # 检查所有(i,   j+1)位置
    mask_10 = (mv_x[1::2, 0::2] == MISSING_VALUE) # 检查所有(i+1, j)位置
    #    如果一个2x2点阵的这三个位置都为空，它就不是4x4细分的
    is_solid_8x8_quadrant_mask = mask_11 & mask_01 & mask_10
    #    反之，如果这三个位置不都为空，它就是4x4细分的
    is_4x4_partitioned_quadrant_mask = ~is_solid_8x8_quadrant_mask
    # 4. 判定宏块分区模式
    #    一个16x16宏块，只要其内部四个8x8区域(2x2点阵)中，有任何一个被4x4细分了，
    #    那么整个宏块的模式就应被视为4x4。
    #    将(h/2, w/2)的2x2点阵掩码，重塑为(h/4, w/4)的4x4点阵(宏块)掩码
    #    如果一个4x4点阵(宏块)内，其4个2x2点阵(四分之一区域)有任何一个为True(被细分)，则结果为True
    has_4x4_sub_partition_mask = np.any(
        is_4x4_partitioned_quadrant_mask.reshape(h // BLOCK_SIZE, 2, w // BLOCK_SIZE, 2),
        axis=(1, 3)
    )
    #    最终的inter4_mask：是候选者，并且内部确实有4x4细分
    inter4_mask = candidates_mask & has_4x4_sub_partition_mask
    #    最终的inter8_mask：是候选者，但内部没有任何4x4细分
    inter8_mask = candidates_mask & ~has_4x4_sub_partition_mask
    
    if np.any(inter16_mask):
        partition_map += np.kron(inter16_mask, np.full((BLOCK_SIZE, BLOCK_SIZE), INTER16x16_CLASS_ID - INTRA_CLASS_ID))
    if np.any(inter8_mask):
        partition_map += np.kron(inter8_mask, np.full((BLOCK_SIZE, BLOCK_SIZE), INTER8x8_CLASS_ID - INTRA_CLASS_ID))
    if np.any(inter4_mask):
        partition_map += np.kron(inter4_mask, np.full((BLOCK_SIZE, BLOCK_SIZE), INTER4x4_CLASS_ID - INTRA_CLASS_ID))
    #frame_index = os.path.basename(mv_path).split('.')[0] # e.g., 'frame_0001'
    #video_name = os.path.basename(os.path.dirname(os.path.dirname(output_path))) # e.g., 'video1'
    #vis_output_path = os.path.join(visualization_dir, f"{video_name}_{frame_index}_partition.png")
    #visualize_and_save_partition_map(partition_map, vis_output_path)
    partition_map_tensor = torch.from_numpy(partition_map).long()
    
    past_partition_map_one_hot = F.one_hot(partition_map_tensor, num_classes=4)

    return past_partition_map_one_hot

def get_partition_maps(raw_mv_dir):
    partition_frames = []
    for file_path in _sorted_files(raw_mv_dir, ".mv"):
        past_partition_map_one_hot = get_single_partition_map(file_path)
        partition_frames.append(past_partition_map_one_hot.permute(2, 0, 1).float())

    return torch.stack(partition_frames, dim=0)

def get_single_dense_mv(raw_mv_path):
    h, w = extract_resolution_from_filename(raw_mv_path)
    mv = np.fromfile(raw_mv_path, dtype=np.int16).reshape((h, w, 2))
    for y in range(0, h, BLOCK_SIZE):
        for x in range(0, w, BLOCK_SIZE):
            block = mv[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]  # shape: (4, 4, 2)
            if np.all(block[..., 0] == MISSING_VALUE):
                continue
            if block[2,2,0] == MISSING_VALUE:
                if block[0,2,0] == MISSING_VALUE and block[2,0,0] == MISSING_VALUE:
                    block[2, 2, 0] = block[0, 0, 0]
                    block[2, 2, 1] = block[0, 0, 1]
                elif block[0,2,0] == MISSING_VALUE and block[2,0,0] != MISSING_VALUE:
                    block[2, 2, 0] = block[2, 0, 0]
                    block[2, 2, 1] = block[2, 0, 1]
                elif block[2,0,0] == MISSING_VALUE and block[0,2,0] != MISSING_VALUE:
                    block[2, 2, 0] = block[0, 2, 0]
                    block[2, 2, 1] = block[0, 2, 1]
                else:
                    block[2, 2, 0] = block[0, 0, 0]
                    block[2, 2, 1] = block[0, 0, 1]
            
            if block[0,2,0] == MISSING_VALUE:
                block[0, 2, 0] = block[0, 0, 0]
                block[0, 2, 1] = block[0, 0, 1]
            if block[2,0,0] == MISSING_VALUE:
                block[2, 0, 0] = block[0, 0, 0]
                block[2, 0, 1] = block[0, 0, 1]
                
            # 遍历 block 中的每个像素
            for i in range(0,block.shape[0], BLOCK_SIZE//2):
                for j in range(0,block.shape[1], BLOCK_SIZE//2):
                    sub_block = block[i:i+BLOCK_SIZE//2, j:j+BLOCK_SIZE//2]
                    if sub_block[1, 1, 0] == MISSING_VALUE:
                        # 尝试使用上方或左方值进行填充
                        if sub_block[0, 1, 0] != MISSING_VALUE:
                            sub_block[1, 1, 0] = sub_block[0, 1, 0]
                            sub_block[1, 1, 1] = sub_block[0, 1, 1]
                        elif sub_block[1, 0, 0] != MISSING_VALUE:
                            sub_block[1, 1, 0] = sub_block[1, 0, 0]
                            sub_block[1, 1, 1] = sub_block[1, 0, 1]
                        else :
                            sub_block[1, 1, 0] = sub_block[0, 0, 0]
                            sub_block[1, 1, 1] = sub_block[0, 0, 1]
                    if sub_block[0,1,0] == MISSING_VALUE:
                        sub_block[0, 1, 0] = sub_block[0, 0, 0]
                        sub_block[0, 1, 1] = sub_block[0, 0, 1]
                    if sub_block[1,0,0] == MISSING_VALUE:
                        sub_block[1, 0, 0] = sub_block[0, 0, 0]
                        sub_block[1, 0, 1] = sub_block[0, 0, 1]
    
    mv[mv == MISSING_VALUE] = 0
    mv = (mv >> 2)
    
    return mv

def get_dense_mvs(raw_mv_dir):
    mv_frames = []
    for file_path in _sorted_files(raw_mv_dir, ".mv"):
        mv = get_single_dense_mv(file_path).astype(np.float32)
        mv_frames.append(torch.from_numpy(mv.transpose(2, 0, 1)))

    return torch.stack(mv_frames, dim=0)

def get_grain_maps(raw_mv_paths, imgs_paths):
    grain_maps = []
    mv_frames = []

    imgs = _sorted_files(imgs_paths, "")
    mvs = _sorted_files(raw_mv_paths, "")

    for i in range(1,7):
        img_path = imgs[i]
        mv_path = mvs[i]

        image = cv2.imread(img_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)  # 参数是低阈值和高阈值

        mv = get_single_dense_mv(mv_path)
        grain_map = compute_block_granularity(mv,edges)
        mv = mv.astype(np.float32)
        mv_frames.append(torch.from_numpy(mv.transpose(2, 0, 1)))
        grain_maps.append(torch.from_numpy(grain_map.transpose(0, 1)))

    mv_frames = torch.stack(mv_frames, dim=0)
    grain_maps = torch.stack(grain_maps, dim=0)
    return grain_maps, mv_frames

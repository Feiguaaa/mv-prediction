import cv2
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

os.environ["OMP_NUM_THREADS"] = "1" 
os.environ["MKL_NUM_THREADS"] = "1" 

cv2.setNumThreads(1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CityTrainDataset(Dataset):
    def __init__(self):
        self.path = './data/cityscapes/train'
        self.train_data = sorted(os.listdir(self.path))


    def __len__(self):
        return len(self.train_data)

    def aug_seq(self, imgs, h, w):
        ih, iw, _ = imgs[0].shape
        x = np.random.randint(0, ih - h + 1)
        y = np.random.randint(0, iw - w + 1)
        for i in range(len(imgs)):
            imgs[i] = imgs[i][x:x+h, y:y+w, :]
        return imgs

    def getimg(self, index):
        data_name = self.train_data[index]
        data_path = os.path.join(self.path, data_name)
        frame_list = sorted(os.listdir(data_path))
        imgs = []
        for i in range(30):
            im = cv2.imread(os.path.join(data_path, frame_list[i]))
            imgs.append(im)
        return  imgs
            
    def __getitem__(self, index):
        imgs = self.getimg(index)
        imgs = self.aug_seq(imgs, 256, 256)
        length = len(imgs)
        if random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_90_CLOCKWISE)
        elif random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_180)
        elif random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_90_COUNTERCLOCKWISE)
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][:, :, ::-1]
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][::-1]
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][:, ::-1]
        for i in range(length):
            imgs[i] = torch.from_numpy(imgs[i].copy()).permute(2, 0, 1)
        return torch.stack(imgs, 0)#n, c, h , w

class CityValDataset(Dataset):
    def __init__(self):
        self.val_data = []
        self.video_path = './data/cityscapes/test'
        self.video_data = sorted(os.listdir(self.video_path))
        for i in self.video_data:
            self.val_data.append(os.path.join(self.video_path, i))
        self.val_data = sorted(self.val_data)

    def __len__(self):
        return len(self.val_data)
        
    def getimg(self, index):
        data = self.val_data[index]
        img_list = sorted(os.listdir(data))
        imgs = []
        for i in range(14):
            im = cv2.imread(os.path.join(data, img_list[i]))
            imgs.append(im)
        return  imgs
            
    def __getitem__(self, index):
        imgs = self.getimg(index)
        name = self.video_data[index]
        length = len(imgs)
        for i in range(length):
            imgs[i] = torch.from_numpy(imgs[i].copy()).permute(2, 0, 1)

        return torch.stack(imgs, 0), name#n, c, h , w

class KittiTrainDataset(Dataset):
    def __init__(self):
        self.path = './data/KITTI/train'
        self.train_data = sorted(os.listdir(self.path))

    def __len__(self):
        return len(self.train_data)


    def aug_seq(self, imgs, h, w):
        ih, iw, _ = imgs[0].shape
        x = np.random.randint(0, ih - h + 1)
        y = np.random.randint(0, iw - w + 1)
        for i in range(len(imgs)):
            imgs[i] = imgs[i][x:x+h, y:y+w, :]
        return imgs

    def getimg(self, index):
        data_name = self.train_data[index]
        data_path = os.path.join(self.path, data_name)
        frame_list = sorted(os.listdir(data_path))
        imgs = []
        for i in range(9):
            im = cv2.imread(os.path.join(data_path, frame_list[i]))
            imgs.append(im)
        return  imgs
            
    def __getitem__(self, index):
        imgs = self.getimg(index)
        imgs = self.aug_seq(imgs, 256, 256)
        length = len(imgs)
        if random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_90_CLOCKWISE)
        elif random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_180)
        elif random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_90_COUNTERCLOCKWISE)
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][:, :, ::-1]
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][::-1]
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][:, ::-1]
        for i in range(length):
            imgs[i] = torch.from_numpy(imgs[i].copy()).permute(2, 0, 1)

        return torch.stack(imgs, 0)#n, c, h , w

class KittiValDataset(Dataset):
    def __init__(self):
        self.val_data = []
        self.video_path = './data/KITTI/test'
        self.video_data = sorted(os.listdir(self.video_path))
        for i in self.video_data:
            self.val_data.append(os.path.join(self.video_path, i))
        self.val_data = sorted(self.val_data)

    def __len__(self):
        return len(self.val_data)
        
    def getimg(self, index):
        data = self.val_data[index]
        img_list = sorted(os.listdir(data))
        imgs = []
        for i in range(9):
            im = cv2.imread(os.path.join(data, img_list[i]))
            imgs.append(im)
        return  imgs
            
    def __getitem__(self, index):
        imgs = self.getimg(index)
        name = self.video_data[index]
        length = len(imgs)
        for i in range(length):
            imgs[i] = torch.from_numpy(imgs[i].copy()).permute(2, 0, 1)

        return torch.stack(imgs, 0), name#n, c, h , w

class VimeoTrainDataset(Dataset):
    def __init__(self):
        self.path = './data/Vimeo/sequences/'
        self.train_data = []
        video_paths = sorted(os.listdir(self.path))
        for i in video_paths:
            video_path_1 = sorted(os.listdir(os.path.join(self.path, i)))
            for j in video_path_1:
                self.train_data.append(os.path.join(os.path.join(self.path, i), j))

    def __len__(self):
        return len(self.train_data)         

    def aug(self, img0, img1, gt, h, w):
        ih, iw, _ = img0.shape
        x = np.random.randint(0, ih - h + 1)
        y = np.random.randint(0, iw - w + 1)
        img0 = img0[x:x+h, y:y+w, :]
        img1 = img1[x:x+h, y:y+w, :]
        gt = gt[x:x+h, y:y+w, :]
        return img0, img1, gt

    def getimg(self, index):
        data = self.train_data[index]
        frame_list = sorted(os.listdir(data))
        ind = [0, 1, 2, 3, 4]
        random.shuffle(ind)
        ind = ind[0]
        img0 = cv2.imdread(frame_list[ind])
        img1 = cv2.imdread(frame_list[ind+1])
        gt = cv2.imdread(frame_list[ind+2])
        return img0, img1, gt
            
    def __getitem__(self, index):
        img0, img1, gt = self.getimg(index)
        img0, img1, gt = self.aug(img0, img1, gt, 224, 224)
        if random.randint(0, 1):
            img0 = cv2.rotate(img0, cv2.ROTATE_90_CLOCKWISE)
            gt = cv2.rotate(gt, cv2.ROTATE_90_CLOCKWISE)
            img1 = cv2.rotate(img1, cv2.ROTATE_90_CLOCKWISE)
        elif random.randint(0, 1):
            img0 = cv2.rotate(img0, cv2.ROTATE_180)
            gt = cv2.rotate(gt, cv2.ROTATE_180)
            img1 = cv2.rotate(img1, cv2.ROTATE_180)
        elif random.randint(0, 1):
            img0 = cv2.rotate(img0, cv2.ROTATE_90_COUNTERCLOCKWISE)
            gt = cv2.rotate(gt, cv2.ROTATE_90_COUNTERCLOCKWISE)
            img1 = cv2.rotate(img1, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if random.uniform(0, 1) < 0.5:
            img0 = img0[:, :, ::-1]
            img1 = img1[:, :, ::-1]
            gt = gt[:, :, ::-1]
        if random.uniform(0, 1) < 0.5:
            img0 = img0[::-1]
            img1 = img1[::-1]
            gt = gt[::-1]
        if random.uniform(0, 1) < 0.5:
            img0 = img0[:, ::-1]
            img1 = img1[:, ::-1]
            gt = gt[:, ::-1]
        img0 = torch.from_numpy(img0.copy()).permute(2, 0, 1)
        img1 = torch.from_numpy(img1.copy()).permute(2, 0, 1)
        gt = torch.from_numpy(gt.copy()).permute(2, 0, 1)
        return torch.stack((img0, img1, gt), 0)


class UCFTrainDataset(Dataset):
    def __init__(self):
        self.path = './data/ucf101_jpeg/jpegs_256/'
        self.train_data = []
        with open(os.path.join('/home/huxiaotao/trainlist01.txt')) as f:
            for line in f:
                video_dir = line.rstrip().split('.')[0]
                video_name = video_dir.split('/')[1]
                self.train_data.append(video_name)

    def __len__(self):
        return len(self.train_data)

    def aug_seq(self, imgs, h, w):
        ih, iw, _ = imgs[0].shape
        x = np.random.randint(0, ih - h + 1)
        y = np.random.randint(0, iw - w + 1)
        for i in range(len(imgs)):
            imgs[i] = imgs[i][x:x+h, y:y+w, :]
        return imgs

    def getimg(self, index):
        video_path = self.train_data[index]
        frame_list = sorted(os.listdir(os.path.join(self.path, video_path)))
        n = len(frame_list)
        max_time = 5 if 5 <= n/10 else int(n/10)
        time_step = np.random.randint(1, max_time + 1)#1, 2, 3, 4, 5
        frame_ind = np.random.randint(0, n-9*time_step)
        frame_inds = [frame_ind+j*time_step for j in range(10)]
        imgs = []
        for i in frame_inds:
            im = cv2.imread(os.path.join(os.path.join(self.path, video_path), frame_list[i]))
            imgs.append(im)
        return  imgs
            
    def __getitem__(self, index):
        imgs = self.getimg(index)
        imgs = self.aug_seq(imgs, 256, 256)
        length = len(imgs)
        if random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_90_CLOCKWISE)
        elif random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_180)
        elif random.randint(0, 1):
            for i in range(length):
                imgs[i] = cv2.rotate(imgs[i], cv2.ROTATE_90_COUNTERCLOCKWISE)
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][:, :, ::-1]
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][::-1]
        if random.uniform(0, 1) < 0.5:
            for i in range(length):
                imgs[i] = imgs[i][:, ::-1]
        for i in range(length):
            imgs[i] = torch.from_numpy(imgs[i].copy()).permute(2, 0, 1)

        return torch.stack(imgs, 0)#n, c, h , w
'''
class VimeoValDataset(Dataset):
    def __init__(self):
        self.val_data = []
        self.video_path = './data/vimeo_interp_test/target/'
        self.data_name = []
        self.video_list = sorted(os.listdir(self.video_path))
        for i in self.video_list:
            self.video_clip_list = sorted(os.listdir(os.path.join(self.video_path, i)))
            for j in self.video_clip_list:
                self.val_data.append(os.path.join(self.video_path, os.path.join(i, j)))
                self.data_name.append(os.path.join(i, j))
        self.val_data = sorted(self.val_data)
        self.data_name = sorted(self.data_name)

    def __len__(self):
        return len(self.val_data)
        
    def getimg(self, index):
        data = self.val_data[index]
        img_list = sorted(os.listdir(data))
        imgs = []
        for i in range(3):
            im = cv2.imread(os.path.join(data, img_list[i]))
            imgs.append(im)
        return  imgs
            
    def __getitem__(self, index):
        imgs = self.getimg(index)
        data_name = self.data_name[index]
        length = len(imgs)
        for i in range(length):
            imgs[i] = torch.from_numpy(imgs[i].copy()).permute(2, 0, 1)
        return torch.stack(imgs, 0), data_name#n, c, h , w
'''

from utils.eval_vimeo_datas import get_single_dense_mv
class VimeoValDataset(Dataset):
    def __init__(self):
        self.samples = []
        self.data_name = []

        self.video_path = '/home/jinxirun/vimeo_septuplet/sequences'
        self.mv_path = '/home/jinxirun/TEST_DATASET'

        # 读取 testlist，每一行类似：00001/0001
        with open('/home/jinxirun/vimeo_septuplet/sep_testlist.txt', 'r') as file:
            folders = [f.strip() for f in file.readlines()]

        for line in folders:
            video_clip_dir = os.path.join(self.video_path, line)
            img_list = sorted(os.listdir(video_clip_dir))

            mv_clip_dir = os.path.join(self.mv_path, line,'raw_mv')
            mv_list = sorted(os.listdir(video_clip_dir))

            num_imgs = len(img_list)

            for i in range(1,num_imgs - 1):
                self.samples.append((video_clip_dir, mv_clip_dir, i))
                self.data_name.append(f"{os.path.join(self.mv_path, line)}-{i}")#(f"{line}_group_{i}")

    def __len__(self):
        return len(self.samples)

    def getimg(self, index):
        video_clip_dir, mv_clip_dir, start = self.samples[index]
        img_list = sorted(os.listdir(video_clip_dir))
        mv_list = sorted(os.listdir(mv_clip_dir))

        imgs = []
        mvs = []
        for i in range(start, start+2):
            imgs.append(cv2.imread(os.path.join(video_clip_dir, img_list[i])))
            
            mv = get_single_dense_mv(os.path.join(mv_clip_dir, mv_list[i]))
            mv = mv.astype(np.float32)
            mvs.append(mv)
            #mv = np.transpose(mv, (2, 0, 1))  # 转换成 CxHxW
            #mv = torch.from_numpy(mv).float()
        return imgs, mvs
            
    def __getitem__(self, index):
        imgs, mvs = self.getimg(index)
        
        name = self.data_name[index]
        imgs = [torch.from_numpy(im).permute(2,0,1) for im in imgs]
        mvs = [torch.from_numpy(mv).permute(2,0,1) for mv in mvs]
        return torch.stack(imgs, 0), torch.stack(mvs, 0), name

import re
def extract_resolution_from_filename(filename):
    match = re.search(r"(\d+)[xX](\d+)", filename)
    if match:
        cols = int(match.group(1))
        rows = int(match.group(2))
        if cols % 4 != 0:
            cols = cols + 4 - cols % 4
        if rows % 4 != 0:
            rows = rows + 4 - rows % 4
        cols = cols//4
        rows = rows//4
        if cols % 4 != 0:
            cols = cols + 4 - cols % 4
        if rows % 4 != 0:
            rows = rows + 4 - rows % 4
        return int(rows), int(cols)
    else:
        raise ValueError(f"Cannot extract resolution from filename: {filename}")

class DavisValDataset(Dataset):
    def __init__(self):
        self.samples = []
        self.data_name = []

        self.video_path = '/home/jinxirun/DAVIS/JPEGImages/480p'
        self.mv_path ='/home/jinxirun/DAVIS/davis_mv_testset' # '/home/jinxirun/DAVIS/MV' #

        for dir in os.listdir(self.mv_path):
            video_clip_dir = os.path.join(self.video_path, dir)
            img_list = sorted(os.listdir(video_clip_dir))

            mv_clip_dir = os.path.join(self.mv_path, dir,'raw_mv')
            mv_list = sorted(os.listdir(video_clip_dir))
            num_imgs = len(img_list)

            for i in range(1,num_imgs - 1):
                if i % 30 == 0 or i % 30 == 29: 
                    continue
                self.samples.append((video_clip_dir, mv_clip_dir, i))
                self.data_name.append(f"{dir}_group_{i}")

    def __len__(self):
        return len(self.samples)

    def getimg(self, index):
        video_clip_dir, mv_clip_dir, start = self.samples[index]
        img_list = sorted(os.listdir(video_clip_dir))
        mv_list = sorted(os.listdir(mv_clip_dir))

        imgs = []
        mvs = []
        
        for i in range(start, start+2):
            img = cv2.imread(os.path.join(video_clip_dir, img_list[i]))
            img = cv2.resize(img, (432, 240), interpolation=cv2.INTER_LINEAR)
            imgs.append(img)

            h, w = extract_resolution_from_filename(os.path.join(mv_clip_dir, mv_list[i]))
            mv = np.fromfile(os.path.join(mv_clip_dir, mv_list[i]), dtype=np.int16).reshape((h, w, 2))
            mv = mv.astype(np.float32)
            mvs.append(mv)
            #mv = np.transpose(mv, (2, 0, 1))  # 转换成 CxHxW
            #mv = torch.from_numpy(mv).float()
        return imgs, mvs
            
    def __getitem__(self, index):
        imgs, mvs = self.getimg(index)
        
        name = self.data_name[index]
        imgs = [torch.from_numpy(im).permute(2,0,1) for im in imgs]
        mvs = [torch.from_numpy(mv).permute(2,0,1) for mv in mvs]
        return torch.stack(imgs, 0), torch.stack(mvs, 0), name

import re

def frame_idx(name):
    # frame_001_1280x720.mv → 1
    return int(re.search(r'frame_(\d+)_', name).group(1))



class TestValDataset(Dataset):
    def __init__(self):
        self.samples = []
        self.data_name = []

        self.video_path = '/home/jinxirun/TESTVIDEOS/video_frames'
        self.mv_path =  '/home/jinxirun/TESTVIDEOS/video_data'

        dirs = sorted(os.listdir(self.mv_path))
        for dir in dirs:#os.listdir(self.mv_path):
            part1, part2 = dir.split("_")

            video_clip_dir = os.path.join(self.video_path, part1)
            img_list = sorted(os.listdir(video_clip_dir))

            mv_clip_dir = os.path.join(self.mv_path, dir)
            mv_list  = sorted(os.listdir(mv_clip_dir))

            num_imgs = min(len(mv_list), len(img_list))

            for i in range(1,num_imgs - 1):
                if i % 30 == 0 or i % 30 == 29: 
                    continue
                self.samples.append((video_clip_dir, mv_clip_dir, i))
                self.data_name.append(f"{dir}_group_{i}")

    def __len__(self):
        return len(self.samples)

    def getimg(self, index):
        video_clip_dir, mv_clip_dir, start = self.samples[index]
        img_list = sorted(os.listdir(video_clip_dir))
        mv_list = sorted(os.listdir(mv_clip_dir), key=frame_idx)

        imgs = []
        mvs = []
        
        for i in range(start, start+2):
            img = cv2.imread(os.path.join(video_clip_dir, img_list[i]))
            imgs.append(img)

            h, w = extract_resolution_from_filename(os.path.join(mv_clip_dir, mv_list[i]))
            mv = np.fromfile(os.path.join(mv_clip_dir, mv_list[i]), dtype=np.int16).reshape((h, w, 2))
            mv = mv.astype(np.float32)
            mvs.append(mv)
            #mv = np.transpose(mv, (2, 0, 1))  # 转换成 CxHxW
            #mv = torch.from_numpy(mv).float()
        return imgs, mvs
            
    def __getitem__(self, index):
        imgs, mvs = self.getimg(index)
        
        name = self.data_name[index]
        imgs = [torch.from_numpy(im).permute(2,0,1) for im in imgs]
        mvs = [torch.from_numpy(mv).permute(2,0,1) for mv in mvs]
        return torch.stack(imgs, 0), torch.stack(mvs, 0), name
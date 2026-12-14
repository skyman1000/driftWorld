import argparse
from omegaconf import OmegaConf
import os
import tqdm
import re

root_path = "xxx"
prefiltered_ids = "./data/mvimgnet2_ids.txt"
   
# 创建任务列表
id_list = []
for catogory_id in os.listdir(root_path):
    if not os.path.isdir(os.path.join(root_path, catogory_id)):
        continue
    for video_id in os.listdir(os.path.join(root_path, catogory_id)):
        id_list.append(os.path.join(catogory_id, video_id))

print(len(id_list))

from concurrent.futures import ThreadPoolExecutor
import threading

ids = []
lock = threading.Lock()

def process_id(id):
    if not os.path.exists(os.path.join(root_path, id, 'poses_bounds.npy')):
        return
    if not os.path.isdir(os.path.join(root_path, id, "cameras")):
        return
    n_frames = len(os.listdir(os.path.join(root_path, id, "cameras")))
    with lock:
        ids.append([id, n_frames])

with ThreadPoolExecutor(max_workers=64) as executor:
    list(tqdm.tqdm(executor.map(process_id, id_list), total=len(id_list)))

print("Number of datasets:", len(ids))

# 根据最大长度将length自动化为10个区间，并输出频次
lengths = [id[1] for id in ids]
lengths.sort()
import numpy as np

# 自动将长度分为10个等分区间
num_bins = 10
if len(lengths) == 0:
    print("No valid ids found.")
else:
    min_length = min(lengths)
    max_length = max(lengths)
    # np.histogram 的 bins 参数可以是区间数
    hist, bin_edges = np.histogram(lengths, bins=num_bins)
    for i in range(num_bins):
        left = int(bin_edges[i])
        right = int(bin_edges[i+1])
        print(f"{left}-{right}: {hist[i]}")
    
with open(prefiltered_ids, "w") as f:
    f.write("\n".join([f"{id} {n_frames}" for id, n_frames in ids]))
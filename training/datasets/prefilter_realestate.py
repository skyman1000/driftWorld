import argparse
from omegaconf import OmegaConf
import os
import tqdm
import re

ids = []

from concurrent.futures import ThreadPoolExecutor
import threading

image_path = "xxx"
prefiltered_ids = "./data/re10k_ids.txt"

ids = []
lock = threading.Lock()

def process_id(id):
    # 判断文件夹名 是16 位数字和字母的组合:
    if not re.fullmatch(r'^[a-zA-Z0-9]{16}$', id):
        return
    if not os.path.isdir(os.path.join(image_path, id)):
        return
    n_frames = len(os.listdir(os.path.join(image_path, id)))
    
    with lock:
        ids.append((id, n_frames))

with ThreadPoolExecutor(max_workers=64) as executor:
    list(tqdm.tqdm(executor.map(process_id, os.listdir(os.path.join(image_path))), total=len(os.listdir(os.path.join(image_path)))))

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
    f.write("\n".join([ids[0] + " " + str(ids[1]) for ids in ids]))
import webdataset as wds
import torch
import numpy as np
import os
import random
from PIL import Image
import random
import io
import json
import tqdm
from .base import DatasetWrapper

from decord import VideoReader

import pandas as pd

class VideoDataset(DatasetWrapper):
    def __init__(self, 
                 video_path,
                 metacsv_path,
                 resolutions,
                 sample_strides,
                 fake_length=100,
                 ):
        super().__init__(fake_length)

        self.video_path = video_path
        self.metacsv_path = metacsv_path
        
        # 第一列是文件名，第二列为caption
        self.metacsv = pd.read_csv(metacsv_path)

        # 找出既在metacsv中又在video_path中的文件
        if os.path.exists("data/video_list.txt"):
            with open("data/video_list.txt", 'r') as f:
                id_list = [int(line.strip()) for line in f.readlines()]
        else:
            id_list = [i for i, f in tqdm.tqdm(enumerate(self.metacsv['video'])) if os.path.exists(os.path.join(video_path, f))]

            with open("data/video_list.txt", 'w') as f:
                for i in id_list:
                    f.write(str(i) + '\n')

        print(f"Found {len(id_list)} videos in {video_path}")

        # caption
        self.video_list = [self.metacsv['video'][i] for i in id_list]
        self.captions = [self.metacsv['prompt'][i] for i in id_list]

        self.resolutions = resolutions

        self.sample_strides = sample_strides

    def __getitem__(self, index):

        index = random.randint(0, len(self.video_list)-1)

        video_path = self.video_list[index]
        caption = self.captions[index]

        random_resolution_index = random.choices(range(len(self.resolutions)), weights=[res[0] for res in self.resolutions], k=1)[0]

        n_frames, image_height, image_width = self.resolutions[random_resolution_index][1:]

        images = []

        try:
            video = VideoReader(os.path.join(self.video_path, video_path))

            # 预期是121帧，获取帧数
            indices = np.arange(len(video))

            available_sample_strides = [s for s in self.sample_strides if (n_frames - 1) * s + 1 <= len(indices)]

            random_sample_stride = random.choice(available_sample_strides)

            random_start = random.randint(0, len(indices) - ((n_frames - 1) * random_sample_stride + 1))
            
            input_view_indices = indices[random_start:random_start+(n_frames - 1) * random_sample_stride + 1:random_sample_stride].tolist()

            for i in input_view_indices:
                # 直接读取为PIL Image
                frame = video[i].asnumpy()
                image = Image.fromarray(frame, mode='RGB')
                w, h = image.size

                # center crop
                if image_height / h > image_width / w:
                    scale = image_height / h
                    new_h = h
                    new_w = int(image_width / scale)
                else:
                    scale = image_width / w
                    new_h = int(image_height / scale)
                    new_w = w

                image = np.array(image.crop(((w - new_w) // 2, (h - new_h) // 2, 
                                                new_w + (w - new_w) // 2, new_h + (h - new_h) // 2)).resize((image_width, image_height))) / 255.0

                images.append(image)
        
        except Exception as e:
            return self.__getitem__((index + 1) % len(self))    

        images = torch.from_numpy(np.stack(images, axis=0)).float().permute(0,3,1,2) * 2 - 1

        text = caption

        return {
            'images': images,
            'text': text
        }
import torch
import numpy as np
import os
import random
from PIL import Image
import random
import cv2

from utils import matrix_to_square, matrix_to_quaternion
from .base import DatasetWrapper
import re

import json

class RealEstateDataset(DatasetWrapper):
    def __init__(self, 
                 image_path,
                 metadata_path,
                 sample_strides,
                 resolutions,
                 novel_sample_strides=None,
                 max_num_scenes=-1,
                 fake_length=None,
                 n_novel_view=0,
                 caption_path=None,
                 prefiltered_ids=None,
                 use_random_novel_cameras=True):
        super().__init__(fake_length)

        self.image_path = image_path
        self.metadata_path = metadata_path

        with open(prefiltered_ids) as f:
            lines = f.readlines()
            lines = [line.strip().split(' ') for line in lines]
            ids = [line[0] for line in lines]
            num_frames = [int(line[1]) for line in lines]
        
        ids = ids if max_num_scenes < 0 else ids[:max_num_scenes]
        num_frames = num_frames if max_num_scenes < 0 else num_frames[:max_num_scenes]

        available_n_frames = set([resolutions[i][1] for i in range(len(resolutions))])

        self.ids = {n_frames: [] for n_frames in available_n_frames}

        for id, length in zip(ids, num_frames):
            for n_frames in available_n_frames:
                if length >= (n_frames - 1) * min(sample_strides) + 1:
                    self.ids[n_frames].append(id)

        print(f'RealEstate Dataset Length: {[str(n_frames) + ": "+ str(len(self.ids[n_frames])) for n_frames in available_n_frames]}')
        
        self.resolutions = resolutions

        self.sample_strides = sample_strides

        self.novel_sample_strides = novel_sample_strides if novel_sample_strides is not None else sample_strides

        self.n_novel_view = n_novel_view

        self.caption_path = caption_path

        self.use_random_novel_cameras = use_random_novel_cameras

    def __getitem__(self, index):

        random_resolution_index = random.choices(range(len(self.resolutions)), weights=[res[0] for res in self.resolutions], k=1)[0]

        n_frames, image_height, image_width = self.resolutions[random_resolution_index][1:]

        index = random.randint(0, len(self.ids[n_frames])-1)

        id = self.ids[n_frames][index]

        try:
            with open(os.path.join(self.metadata_path, id + '.txt'), 'r') as f:
                lines = f.readlines()[1:]

            indices = np.arange(len(lines))

            random_scale = random.uniform(0.8, 1)

            def get_frame(frame_index):
                
                line = lines[frame_index].split(' ')
                filename, intr, extr = line[0], line[1:5], line[7:]

                intr = [float(x) for x in intr]
                _fx, _fy, _cx, _cy = intr

                w2c = np.eye(4)

                extr = [float(x) for x in extr]
                w2c[:3, :] = np.array(extr).reshape(3, 4)

                c2w = np.linalg.inv(w2c)[:3]
                
                if os.path.exists(os.path.join(self.image_path, id, filename + '.png')):
                    image = Image.open(os.path.join(self.image_path, id, filename + '.png')).convert('RGB')
                else:
                    image = Image.open(os.path.join(self.image_path, id, filename + '.jpg')).convert('RGB')

                w, h = image.size

                fx, fy, cx, cy = _fx * w, _fy * h, _cx * w, _cy * h

                # center crop
                if image_height / h > image_width / w:
                    scale = image_height / h / random_scale
                else:
                    scale = image_width / w / random_scale
                    
                new_h = int(image_height / scale)
                new_w = int(image_width / scale)

                image = np.array(image.crop(((w - new_w) // 2, (h - new_h) // 2, 
                                             new_w + (w - new_w) // 2, new_h + (h - new_h) // 2)).resize((image_width, image_height))) / 255.0
 
                intrinsic = np.array([fx * scale / image_width, 
                                      fy * scale / image_height, 
                                      (cx - (w - new_w) // 2) * scale / image_width, 
                                      (cy - (h - new_h) // 2) * scale / image_height])

                return image, c2w, intrinsic

            images = []
            c2ws = []
            intrinsics = []

            available_sample_strides = [s for s in self.sample_strides if (n_frames - 1) * s + 1 <= len(indices)]

            random_sample_stride = random.choice(available_sample_strides)

            random_start = random.randint(0, len(indices) - ((n_frames - 1) * random_sample_stride + 1))
            
            input_view_indices = indices[random_start:random_start+(n_frames - 1) * random_sample_stride + 1:random_sample_stride].tolist()
            
            for i in input_view_indices:            
                image, c2w, intrinsic = get_frame(i)

                images.append(image)
                c2ws.append(c2w)
                intrinsics.append(intrinsic)

            if self.n_novel_view > 0:
               
                if self.use_random_novel_cameras:
                    novel_view_indices = sorted(random.sample(
                            list(range(min(input_view_indices), max(input_view_indices)+1)), 
                            k=self.n_novel_view))
                else:
                    available_sample_strides = [s for s in self.novel_sample_strides if s < random_sample_stride]

                    random_sample_stride = random.choice(available_sample_strides)

                    random_start = random.randint(min(input_view_indices), max(input_view_indices) + 1 - ((n_frames - 1) * random_sample_stride + 1))

                    novel_view_indices = indices[random_start:random_start+(n_frames - 1) * random_sample_stride + 1:random_sample_stride].tolist()

                for i in novel_view_indices:            
                    image, c2w, intrinsic = get_frame(i)

                    images.append(image)
                    c2ws.append(c2w)
                    intrinsics.append(intrinsic)

            # -1 ~ 1
            images = torch.from_numpy(np.stack(images, axis=0)).float().permute(0,3,1,2) * 2 - 1
            c2ws = torch.from_numpy(np.stack(c2ws, axis=0))
            intrinsics = torch.from_numpy(np.stack(intrinsics, axis=0))

            # opencv2opengl
            c2ws[:, :3, 1:3] *= -1 

            R = matrix_to_quaternion(c2ws[:, :3, :3])
            T = c2ws[:, :3, 3]
            cameras = torch.cat([R.float(), T.float(), intrinsics.float()], dim=1)

        except:
            # print(f"Failed to fetch data of Path: {basedir}.")
            return self.__getitem__((index + 1) % len(self))    

        if self.caption_path is None:
            text = ''
        else: 
            try:
                caption = json.load(open(os.path.join(self.caption_path, id + ".json")))[random.choice(['long caption','short caption'])]
                text = caption
            except:
                # print(f"Failed to fetch captions of Path: {basedir}.")
                text = ''     
        
        text = '' + text

        # print(text)
        
        return {
            'images': images[:n_frames],
            'cameras': cameras[:n_frames],
            'text': text,

            'novel_images': images[n_frames:],
            'novel_cameras': cameras[n_frames:],
        }
    
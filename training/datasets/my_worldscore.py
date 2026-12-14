import torch
import numpy as np
import os
import random
from PIL import Image
import random

from utils import matrix_to_square, matrix_to_quaternion, sample_from_dense_cameras
from .base import DatasetWrapper

import json

class WorldScoreDataset(DatasetWrapper):
    def __init__(self, 
                 path,
                 sample_strides=[1/7],
                 resolutions=[[1, 24, 704, 480]],
                 novel_sample_strides=[1/10, 1/9, 1/8],
                 max_num_scenes=-1,
                 fake_length=None,
                 n_novel_view=0):
        super().__init__(fake_length)

        self.ids = []

        for subdir in sorted(os.listdir(path)):
            if not os.path.isdir(os.path.join(path, subdir)):
                continue

            for subsubdir in sorted(os.listdir(os.path.join(path, subdir))):
                if not os.path.isdir(os.path.join(path, subdir, subsubdir)):
                    continue

                for subsubsubdir in sorted(os.listdir(os.path.join(path, subdir, subsubdir))):
                    if not os.path.isdir(os.path.join(path, subdir, subsubdir, subsubsubdir)):
                        continue

                    for subsubsubsubdir in sorted(os.listdir(os.path.join(path, subdir, subsubdir, subsubsubdir))):
                        # if int(subsubsubsubdir) % 10 != 0:
                        #     continue

                        if not os.path.isdir(os.path.join(path, subdir, subsubdir, subsubsubdir, subsubsubsubdir)):
                            continue

                        self.ids.append(os.path.join(subdir, subsubdir, subsubsubdir, subsubsubsubdir))

        print(f'WorldScore Dataset Length: {len(self.ids)}')
            
        self.resolutions = resolutions

        self.sample_strides = sample_strides

        self.novel_sample_strides = novel_sample_strides if novel_sample_strides is not None else sample_strides

        self.n_novel_view = n_novel_view

        self.path = path

        # print(self[0])
        
    def __getitem__(self, index):

        random_resolution_index = random.choices(range(len(self.resolutions)), weights=[res[0] for res in self.resolutions], k=1)[0]

        n_frames, image_height, image_width = self.resolutions[random_resolution_index][1:]

        index = random.randint(0, len(self.ids)-1)

        id = self.ids[index]

        json_path = os.path.join(self.path, id, "sample.json")
        json_data = json.load(open(json_path))

        random_scale = random.uniform(0.8, 1)

        try:
            image_prompt = json_data.get('image_prompt', None)
            text_prompt = json_data.get('text_prompt', "")
            cameras = json_data.get('cameras')
            # image_index = json_data.get('image_index', 0)

            if image_prompt:
                if os.path.exists(image_prompt):
                    image_prompt = Image.open(image_prompt)
                else:
                    raise ValueError(f"Image prompt {image_prompt} does not exist")

                image = image_prompt.convert('RGB')

                w, h = image.size

                if True:
                    # center crop
                    if image_height / h > image_width / w:
                        scale = image_height / h / random_scale
                    else:
                        scale = image_width / w / random_scale
                        
                    new_h = int(image_height / scale)
                    new_w = int(image_width / scale)

                    image = image.crop(((w - new_w) // 2, (h - new_h) // 2, 
                                        new_w + (w - new_w) // 2, new_h + (h - new_h) // 2)).resize((image_width, image_height))

                    for camera in cameras:
                        camera['fx'] = camera['fx'] * scale 
                        camera['fy'] = camera['fy'] * scale 
                        camera['cx'] = (camera['cx'] - (w - new_w) // 2) * scale
                        camera['cy'] = (camera['cy'] - (h - new_h) // 2) * scale

                    # print(h, w, new_h, new_w, cameras[0])

                image = torch.from_numpy(np.array(image)).float().permute(2, 0, 1)[None] / 255.0 * 2 - 1
            else:
                image = None

            cameras = torch.stack([
                torch.from_numpy(np.array([camera['quaternion'][0], camera['quaternion'][1], camera['quaternion'][2], camera['quaternion'][3], camera['position'][0], camera['position'][1], camera['position'][2], camera['fx'] / image_width, camera['fy'] / image_height, camera['cx'] / image_width, camera['cy'] / image_height], dtype=np.float32))
                for camera in cameras
            ], dim=0)

            all_cameras = cameras

            random_stride = random.choice(self.sample_strides)
            random_length = (n_frames - 1) * random_stride
            random_start = random.random() * (1 - random_length)
            end = random_start + random_length

            cameras = sample_from_dense_cameras(all_cameras, torch.linspace(random_start, end, n_frames))

            random_stride = random.choice(self.novel_sample_strides)
            random_length = (self.n_novel_view - 1) * random_stride
            random_start = random.random() * (end - random_start - random_length) + random_start
            end = random_start + random_length

            novel_cameras = sample_from_dense_cameras(all_cameras, torch.linspace(random_start, end, self.n_novel_view))

            text = text_prompt

            masks = torch.zeros(n_frames,)
            if random.random() > 0.5:
                masks[0] = 1

        except:
            # print(f"Failed to fetch data")
            return self.__getitem__((index + 1) % len(self))  

        # print(image, cameras, novel_cameras, masks, text)

        text = '' + text

        # print(text)
        
        return {
            'images': image,
            'cameras': cameras,
            'text': text,

            'novel_cameras': novel_cameras,
            'masks': masks,
        }

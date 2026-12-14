import torch
import numpy as np
import os
import random
from PIL import Image
import random
import cv2

from utils import matrix_to_square, matrix_to_quaternion
from .base import DatasetWrapper

import json

class DL3DV10KDataset(DatasetWrapper):
    def __init__(self, 
                 path,
                 sample_strides,
                 resolutions,
                 novel_sample_strides=None,
                 max_num_scenes=-1,
                 fake_length=None,
                 use_caption=True,
                 prefiltered_ids=None,
                 n_novel_view=0,
                 caption_path=None,
                 use_random_novel_cameras=True):
        super().__init__(fake_length)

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

        print(f'DL3DV Dataset Length: {[str(n_frames) + ": "+ str(len(self.ids[n_frames])) for n_frames in available_n_frames]}')
        
        self.resolutions = resolutions

        self.sample_strides = sample_strides

        self.novel_sample_strides = novel_sample_strides if novel_sample_strides is not None else sample_strides

        self.n_novel_view = n_novel_view

        self.caption_path = caption_path

        self.path = path

        self.use_random_novel_cameras = use_random_novel_cameras

    def __getitem__(self, index):

        random_resolution_index = random.choices(range(len(self.resolutions)), weights=[res[0] for res in self.resolutions], k=1)[0]

        n_frames, image_height, image_width = self.resolutions[random_resolution_index][1:]

        index = random.randint(0, len(self.ids[n_frames])-1)

        id = self.ids[n_frames][index]

        try:
            with open(os.path.join(self.path, id, 'transforms.json'), 'r') as f:
                transforms_json = json.load(f) 

            frames = transforms_json['frames']

            affine = np.array(transforms_json['applied_transform'])

            frames = list(sorted(frames, key=lambda frame: frame['file_path']))

            # filenames_file = [f for f in os.listdir(os.path.join(basedir, 'images_8')) if f.endswith('png')]
            filenames = [frame['file_path'].replace('images/', '') for frame in frames]

            indices = np.arange(len(filenames))

            H, W = transforms_json['h'], transforms_json['w']
            Fx, Fy = transforms_json['fl_x'], transforms_json['fl_y']
            Cx, Cy = transforms_json['cx'], transforms_json['cy']

            k1, k2, p1, p2 = transforms_json['k1'], transforms_json['k2'], transforms_json['p1'], transforms_json['p2']

            random_scale = random.uniform(0.8, 1)

            def get_frame(frame_index):
                
                c2w = np.array(frames[frame_index]['transform_matrix'])
                    
                c2w[:3,:] = affine @ c2w
                c2w = c2w[:3,:]
                
                image = Image.open(os.path.join(self.path, id, 'images_4', filenames[frame_index])).convert('RGB')

                w, h = image.size
                fx, fy = Fx * w / W, Fy * h / H
                cx, cy = Cx * w / W, Cy * h / H

                # if self.undistorted:
                #     mtx = np.array(
                #         [
                #             [fx, 0, cx],
                #             [0, fy, cy],
                #             [0, 0, 1.0],
                #         ],
                #         dtype=np.float32,
                #     )
                #     dist = np.array([k1, k2, p1, p2, 0], dtype=np.float32)
                #     im_data = np.array(image)
                #     arr = cv2.undistort(im_data / 255.0, mtx, dist, None, mtx)
                #     image = Image.fromarray(np.array(arr*255.0, dtype=np.uint8), "RGB")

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
                caption = json.load(open(os.path.join(self.path, id).replace(self.path, self.caption_path) + ".json"))[random.choice(['long caption','short caption'])]
                text = caption
            except:
                # print(f"Failed to fetch captions of Path: {basedir}.")
                text = ''
           
        text = '' + text

        return {
            'images': images[:n_frames],
            'cameras': cameras[:n_frames],
            'text': text,

            'novel_images': images[n_frames:],
            'novel_cameras': cameras[n_frames:],
        }
           
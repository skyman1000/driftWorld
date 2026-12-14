import torch
import numpy as np
import os
import random
from PIL import Image
import random
import io

from utils import import_str

class DatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, fake_length):
        assert fake_length >= 1
        self.fake_length = fake_length

    def __getitem__(self, index):
        return torch.zeros([])
    
    def __len__(self):
        return self.fake_length

class ProbDataset(DatasetWrapper):
    def __init__(self, 
                 datasets,
                 probs,
                 fake_length=100,
                 **kwargs
                 ):
        super().__init__(fake_length)

        self.probs = probs

        self.datasets = []

        for dataset in datasets:
            self.datasets.append(import_str(dataset['module'])(**dataset['args'], fake_length=fake_length, **kwargs))

    def __getitem__(self, index):
        return random.choices(self.datasets, self.probs, k=1)[0][index]

class CombinedDataset(DatasetWrapper):
    def __init__(self, 
                 image_and_text_dataset,
                 camera_dataset,
                 fake_length=100,
                 **kwargs
                 ):
        super().__init__(fake_length)

        self.image_and_text_dataset = import_str(image_and_text_dataset['module'])(**image_and_text_dataset['args'], fake_length=fake_length, **kwargs)
        self.camera_dataset = import_str(camera_dataset['module'])(**camera_dataset['args'], fake_length=fake_length, **kwargs)

    def __getitem__(self, index):
        image_and_text_dict = self.image_and_text_dataset[index]
        cameras_dict = self.camera_dataset[index]

        image = image_and_text_dict['images']
        text = image_and_text_dict['text']

        cameras = cameras_dict['cameras']
        novel_cameras = cameras_dict['novel_cameras']

        cameras[..., -4] = cameras[..., -4] * cameras_dict['images'].shape[3] / image.shape[3]
        cameras[..., -3] = cameras[..., -3] * cameras_dict['images'].shape[2] / image.shape[2]

        novel_cameras[..., -4] = novel_cameras[..., -4] * cameras_dict['images'].shape[3] / image.shape[3]
        novel_cameras[..., -3] = novel_cameras[..., -3] * cameras_dict['images'].shape[2] / image.shape[2]

        return {
            'images': image,
            'text': text,
            'cameras': cameras,
            'novel_cameras': novel_cameras,
        }
    

import torch

from . import base

def collate_fn_for_reconstruction(samples):

    scene_chunk_lens = []
    novel_cameras = []
    novel_images = []

    for sample in samples:
        scene_chunk_lens.extend(sample['scene_chunk_lens'])
        novel_cameras.extend(sample['novel_cameras'])
        novel_images.extend(sample['novel_images'])

    return {
            'images': torch.cat([sample['images'] for sample in samples], dim=0),  
            'cameras': torch.cat([sample['cameras'] for sample in samples], dim=0),
            'scene_chunk_lens': scene_chunk_lens,
            'novel_cameras': torch.stack(novel_cameras, dim=0),
            'novel_images': torch.stack(novel_images, dim=0),
        }

def collate_fn_for_generation(samples):

    return {
            'images': torch.stack([sample['images'] for sample in samples], dim=0),  
            'cameras': torch.stack([sample['cameras'] for sample in samples], dim=0),
            'text': [sample['text'] for sample in samples],
        }
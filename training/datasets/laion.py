import webdataset as wds
import torch
import numpy as np
import os
import random
from PIL import Image
import random
import io
import json

from torchvision import transforms 
from .base import DatasetWrapper

class LaionDataset(DatasetWrapper):
    def __init__(self, 
                 root_path,
                 resolutions,
                 fake_length=100,
                 error_image_path=None,
                 ):
        super().__init__(fake_length)

        urls = sorted([os.path.join(root_path, filename) for filename in os.listdir(root_path) if filename[-3:] == 'tar'])# [:100]
        dataset = wds.WebDataset(urls, shardshuffle=True, cache_dir=None, cache_size=10 ** 10, handler=wds.handlers.warn_and_continue, resampled=True, nodesplitter=wds.shardlists.split_by_node, seed=random.randint(0, 1000000))

        def filter_dataset(item):
            
            if 'txt' not in item:
                return False
            if 'jpg' not in item:
                return False
            if 'json' not in item:
                return False
            else:
                meta = json.loads(item['json'].decode("utf-8"))
                if 'status' not in meta or meta['status'] != 'success':
                    return False

            return True

        filtered_dataset = dataset.select(filter_dataset)

        if error_image_path is not None:
            self.to_tensor = transforms.ToTensor()
            self.error_image = self.to_tensor(Image.open(error_image_path).convert('RGB'))
            self.error_image_h, self.error_image_w = self.error_image.shape[1:]
        else:
            self.error_image = None

        def preprocess_dataset(item):
            output = {}

            output['is_error'] = False

            if True:
                image_data = item['jpg']
                image = Image.open(io.BytesIO(image_data)).convert('RGB')
                w, h = image.size
                output['key'] = item['__key__']

                output["image"] = image
                           
            if True:
                text = item['txt']
                caption = text.decode("utf-8")
                output["text"] = caption

            return output

        self.transformed_dataset = filtered_dataset.map(preprocess_dataset, handler=wds.handlers.warn_and_continue)

        self.iter = iter(self.transformed_dataset)

        self.resolutions = resolutions

    def __getitem__(self, index):

        random_resolution_index = random.choices(range(len(self.resolutions)), weights=[res[0] for res in self.resolutions], k=1)[0]

        # 这里的n_frame其实是batch，因为要避免size不一致的问题
        n_frame, image_height, image_width = self.resolutions[random_resolution_index][1:]

        images = []
        texts = []

        for _ in range(n_frame):
            while True:
                data = next(self.iter)
                if data['is_error']:
                    pass
                else:
                    break

            image, text = data["image"], data['text']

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
            texts.append(text)

        images = torch.from_numpy(np.stack(images, axis=0)).float().permute(0,3,1,2) * 2 - 1

        return {
            'images': images,
            'text': texts
        }
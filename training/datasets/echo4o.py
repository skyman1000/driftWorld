import torch
import numpy as np
import os
import random
from PIL import Image
import random
import io
import json

from .base import DatasetWrapper

def read_jsonl(file_path):
    """
    读取JSONL文件并返回包含所有JSON对象的列表
    
    参数:
        file_path (str): JSONL文件路径
        
    返回:
        list: 包含所有JSON对象的列表
    """
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line_num, line in enumerate(file, 1):
                try:
                    # 解析每行的JSON
                    json_obj = json.loads(line.strip())
                    data.append(json_obj)
                except json.JSONDecodeError as e:
                    print(f"警告: 第{line_num}行解析失败 - {str(e)}")
        print(f"成功读取 {len(data)} 条记录")
        return data
    except FileNotFoundError:
        print(f"错误: 文件 '{file_path}' 不存在")
    except Exception as e:
        print(f"读取文件时发生错误: {str(e)}")
    return None

class Echo4oDataset(DatasetWrapper):
    def __init__(self, 
                 image_path,
                 json_path,
                 resolutions,
                 fake_length=100,
                 ):
        super().__init__(fake_length)

        self.image_path = image_path

        self.json_data = read_jsonl(json_path)

        self.resolutions = resolutions

    def __getitem__(self, index):

        random_resolution_index = random.choices(range(len(self.resolutions)), weights=[res[0] for res in self.resolutions], k=1)[0]

        # 这里的n_frame其实是batch，因为要避免size不一致的问题
        n_frame, image_height, image_width = self.resolutions[random_resolution_index][1:]

        images = []
        texts = []

        def get_data():
            try:
                i = random.randint(0, len(self.json_data) - 1)
                data = self.json_data[i]
                text = data['instruction']
                image_path = os.path.join(self.image_path, os.path.basename(data['output_image']))
                image = Image.open(image_path).convert('RGB')
                return image, text
            except:
                return get_data()

        for _ in range(n_frame):
            image, text = get_data()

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

        assert len(texts) == 1

        return {
            'images': images,
            'text': texts[0]
        }
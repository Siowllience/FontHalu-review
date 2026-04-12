import json
from PIL import Image, ImageDraw
import cv2
from collections import Counter
import os
import argparse
from tqdm import tqdm
parser = argparse.ArgumentParser(description="Process image paths and annotation file.")

parser.add_argument("--image_root_path", type=str, required=True, help="Root path for images.")
parser.add_argument("--annotation_path", type=str, required=True, help="Path to the annotation file.")
parser.add_argument("--image_save_path", type=str, required=True, help="Path to save processed images.")
parser.add_argument("--bbox_save_path", type=str, required=True, help="Path to save bbox imformation.")
args = parser.parse_args()
image_root_path = args.image_root_path
annotation_path = args.annotation_path
image_save_path = args.image_save_path
bbox_save_path = args.bbox_save_path


def get_dominant_color(image_path):
    # 读取图像
    image = cv2.imread(image_path)
    # 转换为RGB颜色空间
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # 将图像重塑为二维数组，每行一个像素的颜色值
    pixels = image.reshape(-1, 3)
    # 将颜色值元组化以便计数
    pixels = [tuple(pixel) for pixel in pixels]
    # 统计每种颜色的出现次数
    color_counts = Counter(pixels)
    # 找到出现次数最多的颜色
    dominant_color = color_counts.most_common(1)[0][0]
    return dominant_color

with open(annotation_path, 'r', encoding='utf-8') as f:
    annotations = json.load(f)

bboxs_information = []
for annotation in tqdm(annotations):
    image_name = list(annotation.keys())[0]
    # color = get_dominant_color(os.path.join(image_root_path, image_name))
    for val in annotation[image_name]:
        image = Image.open(os.path.join(image_root_path, image_name))
        draw = ImageDraw.Draw(image)
        x_min = val['bbox']['x']
        y_min = val['bbox']['y']
        x_max = val['bbox']['x'] + val['bbox']['width']
        y_max = val['bbox']['y'] + val['bbox']['height']

        draw.rectangle([x_min, y_min, x_max, y_max], fill="white")
        new_image_name = image_name.split('.')[-2]+"_"+val['question']+"."+image_name.split('.')[-1]
        os.makedirs(os.path.dirname(os.path.join(image_save_path, new_image_name)), exist_ok=True)

        image.save(os.path.join(image_save_path, new_image_name))
        bbox_information = {
            new_image_name:[val]
        }
        bboxs_information.append(bbox_information)
with open(bbox_save_path, 'w', encoding='utf-8') as f:
    json.dump(bboxs_information, f, indent=4, ensure_ascii=False)
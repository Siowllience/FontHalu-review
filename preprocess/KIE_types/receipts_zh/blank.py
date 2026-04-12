import argparse
import os
import json
from collections import defaultdict
from PIL import Image, ImageDraw
import cv2
from collections import Counter

parser = argparse.ArgumentParser(description="Process paths for dataset")
parser.add_argument("--annotations_path", type=str, required=True, help="Path to annotations directory")
parser.add_argument("--images_path", type=str, required=True, help="Path to images directory")
parser.add_argument("--images_save_path", type=str, required=True, help="Path to save blank images")

args = parser.parse_args()

annotations_path = args.annotations_path
images_path = args.images_path
images_save_path = args.images_save_path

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

image_name = [name for name in os.listdir(images_path) if name.endswith('.jpg')]

items = []
with open(annotations_path, 'r', encoding='utf-8') as f:
    for line in f:
        item = json.loads(line.strip())
        items.append(item)
        
for item in items:
    image_name = item['filename']
    if len(item['bbox']) == 0:
        print(len(item['bbox']))
        continue
    customer_bbox = item['bbox'][0]
    saler_bbox = item['bbox'][1]
    image = Image.open(os.path.join(images_path, image_name))
    draw = ImageDraw.Draw(image)
    color = get_dominant_color(os.path.join(images_path, image_name))
    draw.rectangle([customer_bbox['x'], customer_bbox['y'], customer_bbox['x'] + customer_bbox['width'], customer_bbox['y'] + customer_bbox['height']], fill=color)
    draw.rectangle([saler_bbox['x'], saler_bbox['y'], saler_bbox['x'] + saler_bbox['width'], saler_bbox['y'] + saler_bbox['height']], fill=color)
    image.save(os.path.join(images_save_path, image_name)) 
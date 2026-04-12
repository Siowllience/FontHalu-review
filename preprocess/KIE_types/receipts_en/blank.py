import argparse
import os
import json
from collections import defaultdict
from PIL import Image

parser = argparse.ArgumentParser(description="Process paths for dataset")
parser.add_argument("--annotations_path", type=str, required=True, help="Path to annotations directory")
parser.add_argument("--images_path", type=str, required=True, help="Path to images directory")
parser.add_argument("--images_save_path", type=str, required=True, help="Path to save blank images")

args = parser.parse_args()

annotations_path = args.annotations_path
images_path = args.images_path
images_save_path = args.images_save_path

image_name = [name for name in os.listdir(images_path) if name.endswith('.jpg')]

items = []
with open(annotations_path, 'r', encoding='utf-8') as f:
    for line in f:
        item = json.loads(line.strip())
        items.append(item)
        
for item in items:
    image_name = item['filename']
    paste_bbox = item['bbox'][0]
    cropped_bbox = item['bbox'][1] 
    cropped_bbox
    paste_position = (round(paste_bbox['x']), round(paste_bbox['y']))
    cropped_position = (round(cropped_bbox['x']), round(cropped_bbox['y']), round(cropped_bbox['x'] + cropped_bbox['width']), round(cropped_bbox['y'] + cropped_bbox['height']))
    image = Image.open(os.path.join(images_path, image_name))
    cropped_image = image.crop(cropped_position)
    image.paste(cropped_image, paste_position)
    image.save(os.path.join(images_save_path, image_name))
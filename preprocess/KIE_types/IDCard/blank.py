import argparse
import os
import json
from collections import defaultdict
from PIL import Image

parser = argparse.ArgumentParser(description="Process paths for dataset")
parser.add_argument("--annotations_path", type=str, required=True, help="Path to annotations directory")
parser.add_argument("--images_path", type=str, required=True, help="Path to images directory")
parser.add_argument("--images_save_path", type=str, required=True, help="Path to save blank images")
parser.add_argument("--annotations_save_path", type=str, required=True, help="Path to save processed annotations")

args = parser.parse_args()

annotations_path = args.annotations_path
images_path = args.images_path
images_save_path = args.images_save_path
annotations_save_path = args.annotations_save_path

image_name = [name for name in os.listdir(images_path) if name.endswith('.jpg')]

annotations_dict = defaultdict(list)
with open(annotations_path, 'r', encoding='utf-8') as f:
    content = f.readlines()
data_list = [a.strip().split('\t') for a in content]
for data in data_list:
    im_name = data[0].split('/')[-1]
    data_dict = json.loads(data[1])[0]
    bbox = data_dict['points']
    number = data_dict['transcription']
    annotations_dict[im_name] = [number, bbox]
with open(annotations_save_path, 'w', encoding='utf-8') as f:
    json.dump(annotations_dict, f, indent=4, ensure_ascii=False)
    
for name in image_name:
    image_path = os.path.join(images_path, name)
    image = Image.open(image_path)
    bbox = annotations_dict[name][1]
    paste_position = (bbox[0][0], bbox[0][1])
    x1 = min(num[0] for num in bbox)
    y1 = max(num[1] for num in bbox)
    x2 = max(num[0] for num in bbox)
    y2 = y1 + y1-min(num[1] for num in bbox)
    crop_box = (x1, y1, x2, y2)
    cropped_image = image.crop(crop_box)
    image.paste(cropped_image, paste_position)
    image.save(os.path.join(images_save_path, name))
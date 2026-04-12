# -*- coding: utf-8 -*-
import argparse
import os
import cv2
import json
from collections import defaultdict
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
import uuid
from tqdm import  tqdm

parser = argparse.ArgumentParser(description="Process paths for dataset")
parser.add_argument("--annotations_path", type=str, default="/data/KIE/Blank/receipts_en_annotations/all.jsonl",help="Path to annotations directory")
# parser.add_argument("--images_path", type=str, default="/data/KIE/Blank/IDCard_blank",help="Path to images directory")
#parser.add_argument("--images_save_path", type=str,default="/data/KIE/road_blank", help="Path to save blank images")
parser.add_argument("--annotations_save_path", type=str,default="/data/KIE/Blank/receipts_en_annotations/annotationsV2.json", help="Path to save processed annotations")

args = parser.parse_args()

annotations_path = args.annotations_path
# images_path = args.images_path
annotations_save_path=args.annotations_save_path

datas=[]
with open(annotations_path, 'r', encoding='utf-8') as file:
    for line in file:
        # 去除可能的多余空格或换行符
        line = line.strip()
        # 如果行不为空
        if line:
            # 将 JSON 字符串解析为字典
            data = json.loads(line)
            datas.append(data) # 输出字典

print(datas[0])

new_data=[]
for index in tqdm(range(len(datas))):
    image_name="docvqa/"+datas[index]["filename"]
    boxxs =datas[index]["bbox"]

    for box in boxxs:
        new_dict = {}
        new_id=str(uuid.uuid4())[:8]
        new_question=" ".join(box["label"].split('__')[0].split('_'))
        new_answer=""
        new_box={
            "x":box["x"],
            "y":box["y"],
            "width":box["width"],
            "height":box["height"]
        }
        save={
            "id":new_id,
            "question":new_question,
            "answer":new_answer,
            "bbox":new_box
        }
        new_dict[image_name]=[save]
        new_data.append(new_dict)

with open(annotations_save_path, 'w', encoding='utf-8') as file:
    json.dump(new_data, file, ensure_ascii=False, indent=4)

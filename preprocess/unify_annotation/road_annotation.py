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
parser.add_argument("--annotations_path", type=str, default="/data/KIE/Blank/road_annotations/annotation.json",help="Path to annotations directory")
parser.add_argument("--annotations_save_path", type=str,default="/data/KIE/Blank/road_annotations/annotationsV2.json", help="Path to save processed annotations")

args = parser.parse_args()

annotations_path = args.annotations_path
annotations_save_path=args.annotations_save_path

with open(annotations_path, 'r', encoding='utf-8') as file:
    datas = json.load(file)

new_data=[]
for key,value in tqdm(datas.items()):
    image_name="road/"+key
    boxx =value[0]

    new_dict = {}
    new_id=str(uuid.uuid4())[:8]
    new_question="道路运输证(字和号中间的11位阿拉伯位数)"
    new_answer=""
    new_box={
        "x":boxx[0][0],
        "y":boxx[0][1],
        "width":boxx[1][0]-boxx[0][0],
        "height":boxx[2][1]-boxx[0][1]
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
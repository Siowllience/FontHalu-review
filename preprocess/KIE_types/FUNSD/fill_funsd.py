import os
import json
import cv2
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
import argparse

parser = argparse.ArgumentParser(description="Process paths for dataset.")
parser.add_argument("--annotations_path", type=str, required=True, help="Path to annotations directory")
parser.add_argument("--images_path", type=str, required=True, help="Path to images directory")
parser.add_argument("--images_save_path", type=str, required=True, help="Path to save blank images")
parser.add_argument("--annotations_save_path", type=str, required=True, help="Path to save processed annotations")

args = parser.parse_args()


annotations_path = args.annotations_path
images_path = args.images_path
images_save_path = args.images_save_path
annotations_save_path = args.annotations_save_path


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


annotations_name = os.listdir(annotations_path)
images_name = os.listdir(images_path)

def get_content_form_index_and_fill_blank(bbox: list, index: list, cur_id: int, image: str, color: tuple, draw):
    answer = []
    boxes = []
    for ids in index:
        for id in ids:
            if id == cur_id:
                continue
            for item in bbox:
                if item['id'] == id:
                    answer.append(item['text'])
                    boxes.append(item['box'])
                    x_min, y_min, x_max, y_max = item['box']
                    draw.rectangle([x_min, y_min, x_max, y_max], fill=color)
    return answer, boxes


for name in annotations_name:
    with open(annotations_path + '/' + name, 'r', encoding='utf-8') as f:
        data = json.load(f)
    bboxs = data['form']
    image_name = name.split('.')[-2] + '.png'
    image_path = images_path + '/' + image_name
    color = get_dominant_color(image_path)
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    image_label = []
    for bbox in bboxs:
        if bbox['label'] == "question" and bbox['linking']:
            annotations_ditc = {}
            ans, boxes= get_content_form_index_and_fill_blank(bboxs, bbox['linking'], bbox['id'], image=image, color=color, draw=draw)
            answer = ''.join(ans)
            annotations_ditc['question'] = bbox['text']
            annotations_ditc['answer'] = ans
            annotations_ditc['box'] = boxes
            image_label.append(annotations_ditc)
    image.save(images_save_path + '/' + image_name, format='PNG')
    with open(annotations_save_path + '/' + name, 'w', encoding='utf-8') as f:
        json.dump(image_label, f, indent=4, ensure_ascii=False)
import sys
import tqdm
from PIL import Image, ImageFont, ImageDraw
import random
import uuid
import os
import json
import argparse
from src.fonthalu.font import FontVariants

random.seed(42)
# 创建 ArgumentParser 对象
parser = argparse.ArgumentParser(description="Image processing and annotation generation")

# 定义所有的基本参数
parser.add_argument('--blank_image_root_path', type=str, required=True, help="Root directory for blank images")
parser.add_argument('--font_path', type=str, required=True, help="Font file path")
parser.add_argument('--save_image_path', type=str, required=True, help="Path to save generated images")
parser.add_argument('--save_label_path', type=str, required=True, help="Path to save annotations")
parser.add_argument('--bboxs_file', type=str, required=True, help="Path to annotations JSON file")
parser.add_argument('--answers_file', type=str, required=True, help="Path to answers JSON file")
parser.add_argument('--datasets_name', type=str, required=True, help="Name for datasets")
parser.add_argument('--K', type=int, required=True, help="Number of answers")
parser.add_argument('--font_type', type=str, required=True, choices=['regular', 'bold', 'size', 'spacing'],
                    help="Font type: 'regular','bold', 'size'")
parser.add_argument('--level', default=0, help="Level of varients (e.g., number of times to draw the text)")
parser.add_argument('--char_level', action='store_true', default=False, help="Apply boldness at character level")
parser.add_argument('--char_index', type=int, default=None,
                    help="1 represents the first third of the string, 2 represents a random selection of 1/3 of the string's indices, and 3 represents the last third of the string.")

args = parser.parse_args()

blank_image_root_path = args.blank_image_root_path
font_path = args.font_path
save_image_path = args.save_image_path
save_label_path = args.save_label_path
bboxs_file = args.bboxs_file
answers_file = args.answers_file
datasets_name = args.datasets_name
font_type = args.font_type
K = args.K
# 确保目录存在
os.makedirs(os.path.dirname(save_image_path), exist_ok=True)
os.makedirs(os.path.dirname(save_label_path), exist_ok=True)
with open(args.bboxs_file, 'r', encoding='utf-8') as f:
    datas = json.load(f)

# 用于提取答案
with open(args.answers_file, 'r', encoding='utf-8') as f:
    answers = json.load(f)


def draw_text_in_bbox(image, text, bbox, font_path=None, type=None, level=None, char_level=False, char_index=None):
    """
    在给定的 bbox 中绘制自适应字体大小的文字。

    :param image: PIL.Image 对象
    :param text: 要绘制的文本
    :param bbox: 边界框
    :param font_path: 字体文件路径
    """
    if font_path is None:
        raise ValueError("font_path 参数未提供，请指定字体文件路径。")
    x_min = bbox['x']
    y_min = bbox['y']
    y_max = bbox['y'] + bbox['height']
    box_width = bbox['width']
    box_height = bbox['height']

    # 初始化字体大小
    font_size = 10
    font = ImageFont.truetype(font_path, font_size)
    draw = ImageDraw.Draw(image)

    # 动态调整字体大小，使文字适合 bbox
    while True:
        bbox_text = draw.textbbox((0, 0), text, font=font)
        text_width = bbox_text[2] - bbox_text[0]
        text_height = bbox_text[3] - bbox_text[1]
        if text_width <= box_width and text_height <= box_height:
            font_size += 1
            font = ImageFont.truetype(font_path, font_size)
        else:
            font_size -= 1
            font = ImageFont.truetype(font_path, font_size)
            break
    if type == "bold":
        FontVariants.bold_variants(image, font, (x_min, y_min), text, level, char_level=char_level, char_index=char_index)
    elif type == 'size':
        FontVariants.size_variants(image, font, font_size, font_path, (x_min, y_min), text, size_level=level,
                                   char_index=char_index, char_level=char_level)
    elif type == 'spacing':
        FontVariants.letter_spacing_variants(image, font, (x_min, y_min), text, spacing_level=int(level),
                                             char_index=char_index, char_level=char_level)
    else:
        draw.text((x_min, y_min), text, font=font, fill="black")


labels = []

answers = random.choices(answers, k=K)
for index, ans in tqdm.tqdm(enumerate(answers)):
    print(f"Note: {datasets_name}:{index}")
    question_type_for_ans = ans['question']
    answer_source = ans['answer_source']
    answer = ans['answer']
    templates_len = len(datas)
    data = datas[index % templates_len]
    key = list(data.keys())[0]
    image_name = key.split('/')[-1]
    root_name = key.split('/')[-2]
    image_path = os.path.join(blank_image_root_path, key)
    for qa_pair in data[key]:
        bbox = qa_pair['bbox']
        x_min = bbox['x']
        y_min = bbox['y']
        question = qa_pair['question']
        if question != question_type_for_ans:
            continue
        # try:
        image = Image.open(image_path)
        draw_text_in_bbox(image, answer, bbox, font_path=font_path, type=font_type, level=args.level,
                          char_level=args.char_level, char_index=args.char_index)
        id = str(uuid.uuid4())[:10]
        os.makedirs(os.path.dirname(os.path.join(save_image_path, id + str(index) + '.' + image_name.split('.')[-1])),
                    exist_ok=True)
        image.save(os.path.join(save_image_path, id + str(index) + '.' + image_name.split('.')[-1]))
        label = {os.path.join(datasets_name, id + str(index) + '.' + image_name.split('.')[-1]): [
            {
                "id": str(uuid.uuid4())[:8],
                "question": question,
                "answer": answer,
                "source": answer_source
            }
        ]}
        # print(answer)
        labels.append(label)
        # except Exception as e:
        #     print(e)

with open(save_label_path, 'w', encoding='utf-8') as f:
    json.dump(labels, f, indent=4, ensure_ascii=False)

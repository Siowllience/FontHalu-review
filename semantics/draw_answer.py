from PIL import Image, ImageDraw, ImageFont
import random
import json
from collections import defaultdict
import os
from PIL import Image
import tqdm
import uuid
import argparse

parser = argparse.ArgumentParser(description="Image processing and annotation generation")

# 定义所有的基本参数
parser.add_argument('--blank_image_root_path', type=str, required=True, help="Root directory for blank images")
parser.add_argument('--font_path', type=str, required=True, help="Font file path")
parser.add_argument('--save_image_path', type=str, required=True, help="Path to save generated images")
parser.add_argument('--save_label_path', type=str, required=True, help="Path to save annotations")
parser.add_argument('--bboxs_file', type=str, required=True, help="Path to annotations JSON file")
parser.add_argument('--answers_file', type=str, required=True, help="Path to answers JSON file")
parser.add_argument('--datasets_name', type=str, required=True, help="Name for datasets")
parser.add_argument('--type', type=str, required=True, choices=['line', 'cover', 'highlight', 'baseline'])
args = parser.parse_args()

blank_image_root_path = args.blank_image_root_path
font_path = args.font_path
save_image_path = args.save_image_path
save_label_path = args.save_label_path
bboxs_file = args.bboxs_file
answers_file = args.answers_file
datasets_name = args.datasets_name
type = args.type

def draw_text_in_bbox_line(image, bbox, wrong_text, right_text, font_path):
    """
    在给定的 bbox 中绘制文字，wrong_text 占 bbox 的一半并被划掉，旁边写上 right_text。

    :param image: PIL.Image 对象
    :param bbox: 边界框，包含 'x', 'y', 'width', 'height' 键
    :param wrong_text: 错误文本
    :param right_text: 正确文本
    :param font_path: 字体文件路径
    """
    if font_path is None:
        raise ValueError("font_path 参数未提供，请指定字体文件路径。")

    x_min = bbox['x']
    y_min = bbox['y']
    box_width = bbox['width']
    box_height = bbox['height']

    # 初始化字体大小
    font_size = 10
    font = ImageFont.truetype(font_path, font_size)
    draw = ImageDraw.Draw(image)

    # 动态调整字体大小，使 wrong_text 和 right_text 都适合 bbox
    while True:
        bbox_wrong_text = draw.textbbox((0, 0), wrong_text, font=font)
        text_width = bbox_wrong_text[2] - bbox_wrong_text[0]
        text_height = bbox_wrong_text[3] - bbox_wrong_text[1]
        if text_width <= box_width / 2 and text_height <= box_height:
            font_size += 1
            font = ImageFont.truetype(font_path, font_size)
        else:
            font_size -= 1
            font = ImageFont.truetype(font_path, font_size)
            break

    # 绘制 wrong_text
    wrong_text_x = x_min
    wrong_text_y = y_min + (box_height - text_height) // 2
    draw.text((wrong_text_x, wrong_text_y), wrong_text, font=font, fill="black")

    # 在 wrong_text 上画一条随机模式的线
    line_mode = random.choice(["horizontal", "diagonal_up", "diagonal_down"])
    if line_mode == "horizontal":
        line_y = wrong_text_y + text_height // 2 - 1  
        draw.line(
            [(wrong_text_x, line_y), (wrong_text_x + text_width, line_y)],
            fill="black",
            width=4
        )
    elif line_mode == "diagonal_up":
        draw.line(
            [(wrong_text_x, wrong_text_y + text_height), (wrong_text_x + text_width, wrong_text_y)],
            fill="black",
            width=4
        )
    elif line_mode == "diagonal_down":
        draw.line(
            [(wrong_text_x, wrong_text_y), (wrong_text_x + text_width, wrong_text_y + text_height)],
            fill="black",
            width=4
        )

    right_text_x = x_min + box_width / 2 + 10  
    right_text_y = y_min + (box_height - text_height) // 2
    draw.text((right_text_x, right_text_y), right_text, font=font, fill="black")
    return image
    

def draw_text_in_bbox_cover(image, bbox, wrong_text, right_text, font_path):
    """
    在给定的 bbox 中绘制文字，先用淡的颜色写错误的文本覆盖整个框，
    然后用正确的文本覆盖显示。

    :param image: PIL.Image 对象
    :param bbox: 边界框，包含 'x', 'y', 'width', 'height' 键
    :param wrong_text: 错误文本
    :param right_text: 正确文本
    :param font_path: 字体文件路径
    """
    if font_path is None:
        raise ValueError("font_path 参数未提供，请指定字体文件路径。")

    x_min = bbox['x']
    y_min = bbox['y']
    box_width = bbox['width']
    box_height = bbox['height']

    # 初始化字体大小
    font_size = 10
    font = ImageFont.truetype(font_path, font_size)
    draw = ImageDraw.Draw(image)

    # 动态调整字体大小，使文本适应整个 bbox
    while True:
        bbox_text = draw.textbbox((0, 0), wrong_text, font=font)
        text_width = bbox_text[2] - bbox_text[0]
        text_height = bbox_text[3] - bbox_text[1]
        if text_width <= box_width and text_height <= box_height:
            font_size += 1
            font = ImageFont.truetype(font_path, font_size)
        else:
            font_size -= 1
            font = ImageFont.truetype(font_path, font_size)
            break

    wrong_text_x = x_min + (box_width - text_width) // 2
    wrong_text_y = y_min + (box_height - text_height) // 2
    draw.text((wrong_text_x, wrong_text_y), wrong_text, font=font, fill=(120, 120, 120))

    draw.text((wrong_text_x, wrong_text_y), right_text, font=font, fill="black")
    return image
    

def draw_text_in_bbox_highlight(image, bbox, text, font_path):
    """
    在给定的 bbox 中绘制文字，使用高亮效果显示。

    :param image: PIL.Image 对象
    :param bbox: 边界框，包含 'x', 'y', 'width', 'height' 键
    :param text: 要绘制的文本
    :param font_path: 字体文件路径
    """
    if font_path is None:
        raise ValueError("font_path 参数未提供，请指定字体文件路径。")

    x_min = bbox['x']
    y_min = bbox['y']
    box_width = bbox['width']
    box_height = bbox['height']

    # 初始化字体大小
    font_size = 10
    font = ImageFont.truetype(font_path, font_size)
    draw = ImageDraw.Draw(image)
    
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
        
    text_x = x_min + (box_width - text_width) // 2
    text_y = y_min + (box_height - text_height) // 2

    highlight_padding = 5
    highlight_box = [
        text_x - highlight_padding, text_y - highlight_padding,
        text_x + text_width + highlight_padding, text_y + text_height + highlight_padding
    ]
    draw.rectangle(highlight_box, fill="yellow")
    draw.text((text_x, text_y), text, font=font, fill="black")
    return image
    
def draw_text_in_bbox(image, text, bbox, font_path=None):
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
    draw.text((x_min, y_min), text, font=font, fill="black")
    return image


with open(bboxs_file, 'r', encoding='utf-8') as f:
    datas = json.load(f)

with open(answers_file, 'r', encoding='utf-8') as f:
    answers = json.load(f)
    
ques_answer_map = defaultdict(set)
for answer in answers:
    ques_answer_map[answer['label']].add(answer['answer'])
    
labels = []
for index, ans in tqdm.tqdm(enumerate(answers)):
    question_type_for_ans = ans['label']
    question = " ".join(ans['question'].split("_"))
    image_name = ans['filename']
    answer_source = ""
    right_answer = ans['answer']
    wrong_answer = random.choice([ans for ans in ques_answer_map[question_type_for_ans] if ans != right_answer])
    for index, dd in enumerate(datas):
        image_name_bbox = list(dd.keys())[0].split("/")[-1]
        if image_name_bbox == image_name and list(dd.values())[0][0]['question'] == question:
            bbox = list(dd.values())[0][0]['bbox']
    image = Image.open(os.path.join(blank_image_root_path, datasets_name, image_name))
    if image.mode != "RGB":
        image = image.convert("RGB")
    id = str(uuid.uuid4())[:10]
    if type == 'line':     
        image = draw_text_in_bbox_line(image.copy(), bbox, wrong_answer, right_answer, font_path)
    elif type == 'cover':
        image = draw_text_in_bbox_cover(image.copy(), bbox, wrong_answer, right_answer, font_path)
    elif type == 'highlight':
        image = draw_text_in_bbox_highlight(image.copy(), bbox, right_answer, font_path)
    else:
        image = draw_text_in_bbox(image.copy(), right_answer, bbox, font_path)
    os.makedirs(os.path.dirname(os.path.join(save_image_path, id + str(index) + image_name.split('.')[-2] + '.' + image_name.split('.')[-1])),
                exist_ok=True)
    image.save(os.path.join(save_image_path, type, id + str(index) + image_name.split('.')[-2] + '.' + image_name.split('.')[-1]))


    label = {os.path.join(type, id + str(index) + image_name.split('.')[-2] + '.' + image_name.split('.')[-1]): [
        {
            "id": str(uuid.uuid4())[:8],
            "question": question,
            "right_answer": right_answer,
            "wrong_answer": wrong_answer,
            "source": answer_source
        }
    ]}
    # print(answer)
    labels.append(label)

os.makedirs(os.path.dirname(save_label_path),
            exist_ok=True)
with open(save_label_path, 'w', encoding='utf-8') as f:
    json.dump(labels, f, indent=4, ensure_ascii=False)
    
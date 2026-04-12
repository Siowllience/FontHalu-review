# -*- coding: utf-8 -*-
import os
import json
import cv2
from collections import Counter
from PIL import Image, ImageDraw, ImageFont

#############################
annotations_path = "/data/KIE/SROIE/0325updated.task1train(626p)"
images_path = "/data/KIE/SROIE/0325updated.task1train(626p)"
answer_path="/data/KIE/SROIE/0325updated.task2train(626p)"

images_save_path = "/data/KIE/sroie_blank"
annotations_save_path = "/data/KIE/sroie_annotations"
#############################

annotations_name = os.listdir(annotations_path)
images_name = os.listdir(images_path)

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

def get_content_form_index_and_fill_blank(bbox: list, index: list, cur_id: int, image: str, color: tuple, draw):
    answer = ''
    boxes = []
    for ids in index:
        for id in ids:
            if id == cur_id:
                continue
            for item in bbox:
                if item['id'] == id:
                    answer += item['text']
                    boxes.append(item['box'])
                    x_min, y_min, x_max, y_max = item['box']
                    draw.rectangle([x_min, y_min, x_max, y_max], fill=color)
    return answer, boxes

def find_key_by_value(d, target_value):
    for key, value in d.items():
        if value == target_value:
            return key
    return None

#有几个空的
num=0
from tqdm import tqdm
for name in tqdm(annotations_name):
    if(name.endswith("txt")):
        #print(name)
        #找到问题和答案txt:
        answerfile=answer_path+"/"+name
        annotations_file=annotations_path + '/' + name
        image_file=images_path+"/"+name.replace(".txt",".jpg")

        #加载答案
        with open(answerfile, 'r', encoding='utf-8') as file:
            answer_data = json.load(file)
        #找到对应的box
        #加载注释路径
        box_text_dict={}
        with open(annotations_file, 'r', encoding='utf-8') as file:
            for line in file:
                parts = line.strip().split(',')
                # 前 8 个是边界框坐标
                box = list(map(int, parts[:8]))
                # 剩下的是文本内容
                text = ','.join(parts[8:]).strip()
                # 组合为字典
                box_text_dict[text]=box
        text_to_box={}
        for question,value in answer_data.items():
            flag=False
            #print(question)
            for k,v in box_text_dict.items():
                #print(k)
                if value in k:
                    text_to_box[value]=v
                    flag=True
                    break
            if flag==False:
                text_to_box[value]=None
                num+=1
                #print(num)

        #bboxs = data['form']
        color = get_dominant_color(image_file)
        image = Image.open(image_file).convert("RGB")
        draw = ImageDraw.Draw(image)

        image_label = []
        for text,box in text_to_box.items():
            if box !=None :
                annotations_ditc = {}
                question=find_key_by_value(answer_data,text)
                annotations_ditc['question'] = question
                annotations_ditc['answer'] = text
                x_min = box[0]
                y_min = box[1]
                x_max = box[4]
                y_max = box[5]
                annotations_ditc['box'] = [[x_min,y_min,x_max,y_max]]
                image_label.append(annotations_ditc)
                draw.rectangle([x_min, y_min, x_max, y_max], fill=color)
        image.save(images_save_path + '/' + name.replace(".txt",".jpg"), format='JPEG')
        with open(annotations_save_path + '/' + name.replace(".txt",".json"), 'w', encoding='utf-8') as f:
            json.dump(image_label, f, indent=4, ensure_ascii=False)

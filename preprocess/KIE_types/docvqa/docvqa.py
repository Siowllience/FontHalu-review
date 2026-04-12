# -*- coding: utf-8 -*-
import json
import os
import zipfile
import numpy as np
from tqdm import tqdm
from PIL import Image as pil_image
from paddleocr import PaddleOCR, draw_ocr
from tqdm import tqdm
ocr = PaddleOCR(use_angle_cls=True, lang="ch")
from collections import defaultdict
train_annotations_path = "/data/docvqa/train_v1.0_withQT.json"
val_annotations_path ="data/docvqa/val_v1.0_withQT.json"
images_path = "/data/KIE/docvqa/spdocvqa_images"
images_save_path = "/data/KIE/docvqa_blank"
annotations_save_path = "/data/KIE/docvqa_annotations"

with open(train_annotations_path, 'r', encoding='utf-8') as f:
    train_data = json.load(f)
with open(val_annotations_path, 'r', encoding='utf-8') as f:
    val_data = json.load(f)
train_data=train_data['data']
val_data=val_data['data']
datas=train_data+val_data
# {'questionId': 337, 'question': 'what is the date mentioned in this letter?',
#  'question_types': ['handwritten', 'form'],
#  'image': 'documents/xnbl0037_1.png',
#  'docId': 279, 'ucsf_document_id': 'xnbl0037',
#  'ucsf_document_page_no': '1',
#  'answers': ['1/8/93'], 'data_split': 'train'}
print(len(datas))
type_dict={}

def get_json():
    save_annotations= defaultdict(list)
    for data in tqdm(datas):
        type_dict[str(data['question_types'])] = type_dict.get(str(data['question_types']), 0) + 1
        #只保留layout和table的种类
        if "layout" in data["question_types"] or "table/list" in data["question_types"]:
            image_name = data["image"].split('/')[-1]
            image_path = os.path.join(images_path,image_name)
            question=data["question"]
            answer=data["answers"][0]

            image = pil_image.open(image_path).convert('RGB')
            result = ocr.ocr(np.array(image), cls=True)
            result = result[0]
            boxes = [line[0] for line in result]
            txts = [line[1][0] for line in result]
            scores = [line[1][1] for line in result]

            for index in range(len(txts)):
                txt=txts[index]
                box=boxes[index]
                if(txt==answer):
                    save_annotations_dict = {}
                    save_box=[]
                    save_box.append(box[0][0])
                    save_box.append(box[0][1])
                    save_box.append(box[2][0])
                    save_box.append(box[2][1])
                    save_annotations_dict["question"]=question
                    save_annotations_dict["answer"]=answer
                    save_annotations_dict["box"]=save_box
                    save_annotations[image_name].append(save_annotations_dict)

                    # 每个问题保存一个注释
                    with open(annotations_save_path + '/' + "save_file.json", 'w', encoding='utf-8') as f:
                        json.dump(save_annotations, f, ensure_ascii=False, indent=4)

def get_annotations():
    # 示例：使用绝对路径
    with open("/data/KIE/docvqa_annotations/save_file.json", "r", encoding="utf-8") as json_file:
        data = json.load(json_file)



if __name__ == "__main__":
    get_json()
    get_annotations()







# -*- coding: utf-8 -*-
import re
import argparse
import os
import json
from paddleocr import PaddleOCR, draw_ocr
from re_class import re_class

parser = argparse.ArgumentParser(description="Process paths for dataset")
parser.add_argument("--source_piture_path", type=str,
                    default="/data/KIE/",
                    help="source_piture:no blank")
parser.add_argument("--blank_piture_path", type=str,
                    default="/data/KIE/Blank",
                    help="Path to images directory")
parser.add_argument("--annotations_path", type=str,
                    default="/data/KIE/Blank/express_number_annotations/annotationsV2.json",
                    help="annotations_path")
parser.add_argument("--answer_save_folder_path", type=str,
                    default="/data/KIE/answer/express_number",
                    help="Path to save processed annotations")
parser.add_argument("--dataset_name", type=str,
                    default="express_number",
                    help="dataset_name")

#OCR抽取
def OCR_recognition(dataset_name,source_pitrue_paths,annotations,filename):
    ocr = PaddleOCR(use_angle_cls=True, lang="ch")

    def get_text(image_path):
        result = ocr.ocr(image_path)
        if not result or result is None:
            return ""
        text_list = []
        for box in result:
            if box:
                for line in box:
                    if line and len(line) > 1:
                        text_list.append(line[-1][0])
        return "\n".join(text_list)

    ocr_datas=[]
    answers = set()
    for data_dict in annotations:
        #取出image_name和meta_datas
        image_name, meta_datas = next(iter(data_dict.items()))
        source_pitrue_path = os.path.join(source_pitrue_paths, image_name)

        #一张图片有几个问题
        questions=[]
        for meta_data in meta_datas:
            questions.append(meta_data["question"])
        #OCR识别文本
        try:
            text = get_text(source_pitrue_path)
            re_text=re_class.get_re(dataset_name)
            print(text)
            res_list = re_text(text,questions)#re提取。对应questions
            print(res_list)
            for index in range(len(res_list)):
                res=res_list[index]
                if(res !=None and res != "" and res not in answers):
                    question=questions[index]
                    answers.add(res)
                    ocr_datas.append(
                        {
                            "question":question,
                            "answer":res,
                            "answer_source":"ocr_result"
                        }
                    )
        except Exception as e:
            print(e)
    with open(filename, "w", encoding="utf-8") as json_file:
        json.dump(list(ocr_datas), json_file, ensure_ascii=False, indent=4)
    return




if __name__ == "__main__":
    args = parser.parse_args()
    source_pitrue_paths = args.source_piture_path
    annotations_path = args.annotations_path
    number_save_path = args.answer_save_folder_path
    dataset_name = args.dataset_name

    if not os.path.exists(number_save_path):
        os.makedirs(number_save_path)
        print(f"创建文件夹: {number_save_path}")

    #先打开注释文件
    with open(annotations_path, "r", encoding="utf-8") as file:
        annotations = json.load(file)

    question_template = "What's the {} in the image? Only return the {}."

    file_names=["ocr_result.json"]
    # 进行OCR识别
    filename1=os.path.join(number_save_path,file_names[0])
    OCR_recognition(dataset_name,source_pitrue_paths,annotations,filename1)
    print(f"{dataset_name}数据集OCR识别完成!")
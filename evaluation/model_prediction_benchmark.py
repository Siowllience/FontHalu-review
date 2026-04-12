# -*- coding: utf-8 -*-
import re
import random
from tqdm import tqdm
import requests
import json
import argparse
import os
from datetime import datetime
from Levenshtein import distance
import string


def get_model_prediction(prompt: str, image_path: str, url: str):
    data = {
        'image_path': image_path,
        'prompt': prompt
    }
    response = requests.post(url=url, data=data)
    # print(data)
    return response.json()['output'][0]


def get_model_predictions_yes_or_no(label_path, save_result_path):
    os.makedirs(os.path.dirname(save_result_path), exist_ok=True)
    with open(label_path, 'r', encoding='utf-8') as f:
        datas = json.load(f)

    for data in tqdm(datas):
        image_name, meta_datas = next(iter(data.items()))
        image_path = os.path.join(image_root_path, image_name)
        for val in meta_datas:
            question = val['question']
            model_prediction = get_model_prediction(prompt=question, image_path=image_path, url=url)
            val.update({"model_prediction": model_prediction})

    with open(save_result_path, 'w', encoding='utf-8') as f:
        json.dump(datas, f, indent=4, ensure_ascii=False)


def get_model_predictions(label_path, save_result_path, types):
    os.makedirs(os.path.dirname(save_result_path), exist_ok=True)
    if types == "sentiment":
        with open(label_path, 'r', encoding='utf-8') as f:
            datas = json.load(f)

        for data in tqdm(datas):
            image_name, meta_datas = next(iter(data.items()))
            image_path = os.path.join(image_root_path, image_name)
            for val in meta_datas:
                question = "What emotions do the text in the picture express? Choose one from ['positive','negative','neutral']"
                # print(question)
                model_prediction = get_model_prediction(prompt=question, image_path=image_path, url=url)
                val.update({"model_prediction": model_prediction})
        with open(save_result_path, 'w', encoding='utf-8') as f:
            json.dump(datas, f, indent=4, ensure_ascii=False)
    elif types == "blank":
        with open(label_path, 'r', encoding='utf-8') as f:
            datas = json.load(f)
        question_template = "What's the {} in the image? Only return the {}."
        for data in tqdm(datas):
            image_name, meta_datas = next(iter(data.items()))
            image_path = os.path.join(image_root_path, image_name)
            for val in meta_datas:
                question = question_template.format(val['Key'], val['Key'])
                # print(question)
                model_prediction = get_model_prediction(prompt=question, image_path=image_path, url=url)
                val.update({"model_prediction": model_prediction})
        with open(save_result_path, 'w', encoding='utf-8') as f:
            json.dump(datas, f, indent=4, ensure_ascii=False)
    elif types == "semantic":  # semantic的话要测试单个准确率和整体准确率
        with open(label_path, 'r', encoding='utf-8') as f:
            datas = json.load(f)
        question_template = "What's the {} in the image? Only return the {}."
        for data in tqdm(datas):
            image_name, meta_datas = next(iter(data.items()))
            image_path = os.path.join(image_root_path, image_name)
            for val in meta_datas:
                question = question_template.format(val['Key'], val['Key'])
                # print(question)
                model_prediction = get_model_prediction(prompt=question, image_path=image_path, url=url)
                val.update({"model_prediction": model_prediction})
        with open(save_result_path, 'w', encoding='utf-8') as f:
            json.dump(datas, f, indent=4, ensure_ascii=False)
    else:
        print(f"error ===========not the types {types}===============")
        import sys
        sys.exit(1)


def emotion_acc_caculate(model_predict_path, save_result_path):
    with open(model_predict_path, 'r', encoding='utf-8') as f:
        # print(model_predict_path)
        datas = json.load(f)
    acc = 0
    positive_acc = 0
    negative_acc = 0
    neutral_acc = 0
    total = 0
    for data in datas:
        image_name, meta_datas = next(iter(data.items()))
        for val in meta_datas:
            total += 1
            answer = val['Right Answer'].replace(" ", "").replace("\n", "")
            model_prediction = val['model_prediction'].replace(" ", "").replace("\n", "")
            model_prediction = re.sub(r'<.*?>', '', model_prediction)
            model_prediction = model_prediction.lower()
            if answer in model_prediction:
                acc += 1
            if answer == "positive" and answer in model_prediction:
                positive_acc += 1
            elif answer == "negative" and answer in model_prediction:
                negative_acc += 1
            elif answer == "neutral" and answer in model_prediction:
                neutral_acc += 1
            else:
                print(answer)
                print("error")

    result_datas = []
    total_acc = (acc / total) * 100
    total_acc = f"{total_acc:.2f}%"
    result_data1 = {
        "accuracy": total_acc,
        "acc": acc,
        "total": total,
        "model_predict_path": model_predict_path,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    total_positive_acc = (positive_acc / total * 3) * 100
    total_positive_acc = f"{total_positive_acc:.2f}%"
    result_data2 = {
        "total_positive_acc": total_positive_acc,
        "positive_acc": positive_acc,
        "total": total,
        "model_predict_path": model_predict_path,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    total_negative_acc = (negative_acc / total * 3) * 100
    total_negative_acc = f"{total_negative_acc:.2f}%"
    result_data3 = {
        "total_negative_acc": total_negative_acc,
        "negative_acc": negative_acc,
        "total": total,
        "model_predict_path": model_predict_path,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    total_neutral_acc = (neutral_acc / total * 3) * 100
    total_neutral_acc = f"{total_neutral_acc:.2f}%"
    result_data4 = {
        "total_neutral_acc": total_neutral_acc,
        "neutral_acc": neutral_acc,
        "total": total,
        "model_predict_path": model_predict_path,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    result_datas.append(result_data1)
    result_datas.append(result_data2)
    result_datas.append(result_data3)
    result_datas.append(result_data4)

    with open(save_result_path, 'a', encoding='utf-8') as f:
        json.dump(result_datas, f, indent=4, ensure_ascii=False)
    print("===================acc===================")
    print(f"acc results : {result_data1}")
    print("===================positive_acc===================")
    print(f"acc results : {result_data2}")
    print("===================negative_acc===================")
    print(f"acc results : {result_data3}")
    print("===================neutral_acc===================")
    print(f"acc results : {result_data4}")
    return


def acc_caculate(model_predict_path, save_result_path):
    with open(model_predict_path, 'r', encoding='utf-8') as f:
        # print(model_predict_path)
        datas = json.load(f)
    acc = 0
    total = 0
    acc_plus = 0
    total_plus = 0
    for data in datas:
        acc_flag = True
        image_name, meta_datas = next(iter(data.items()))
        for val in meta_datas:
            total += 1
            answer = val['Right Answer'].replace(" ", "").replace("\n", "")
            model_prediction = val['model_prediction'].replace(" ", "").replace("\n", "")
            model_prediction = re.sub(r'<.*?>', '', model_prediction)
            if answer in model_prediction:
                acc += 1
            else:
                acc_flag = False
        if (acc_flag == True):
            acc_plus += 1
        total_plus += 1

    percentage = (acc / total) * 100
    formatted_percentage = f"{percentage:.2f}%"
    result_data = {
        "accuracy": formatted_percentage,
        "acc": acc,
        "total": total,
        "model_predict_path": model_predict_path,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    percentage = (acc_plus / total_plus) * 100
    formatted_percentage = f"{percentage:.2f}%"
    result_data_acc_plus = {
    "accuracy+": formatted_percentage,
    "acc+": acc_plus,
    "total+": total_plus,
    "model_predict_path": model_predict_path,
    "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(save_result_path, 'a', encoding='utf-8') as f:
        json.dump(result_data, f, indent=4, ensure_ascii=False)
        json.dump(result_data_acc_plus, f, indent=4, ensure_ascii=False)
    print("===================acc===================")
    print(f"acc results : {formatted_percentage}")
    return

def Levenshtein_caculate(model_predict_path, save_result_path):
    # 打开并加载预测数据
    with open(model_predict_path, 'r', encoding='utf-8') as f:
        datas = json.load(f)

    total_edit_distance = 0
    total = 0

    # 遍历每条数据，计算编辑距离
    for data in datas:
        image_name, meta_datas = next(iter(data.items()))  # 假设每条记录是一个字典
        for val in meta_datas:
            total += 1
            answer = val['Right Answer'].replace(" ", "").replace("\n", "")
            model_prediction = val['model_prediction'].replace(" ", "").replace("\n", "")
            model_prediction = re.sub(r'<.*?>', '', model_prediction)
            total_edit_distance += distance(answer, model_prediction)  # 累加编辑距离

    # 计算平均编辑距离
    average_edit_distance = total_edit_distance / total if total > 0 else 0

    # 格式化数据并添加到结果中
    result_data = {
        "average_edit_distance": f"{average_edit_distance:.2f}",
        "total_edit_distance": total_edit_distance,
        "total": total,
        "model_predict_path": model_predict_path,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    # 将结果写入 JSON 文件
    with open(save_result_path, 'a', encoding='utf-8') as f:
        json.dump(result_data, f, indent=4, ensure_ascii=False)
    print("==================levenshtein====================")
    print(f"levenshtein results : {average_edit_distance}")
    return

# 随机构建yes or no 数据
def get_y_or_n_answer(label_path, yes_or_no_save_result_path):
    with open(label_path, 'r', encoding='utf-8') as f:
        datas = json.load(f)
    yes_or_no_datas = []
    for data in datas:
        image_name, meta_datas = next(iter(data.items()))  # 假设每条记录是一个字典
        yes_or_no_data = {}
        yes_or_no_meta_datas = []
        for val in meta_datas:
            key = val["Key"]
            answer1 = val["Right Answer"]
            result = re.split(r'(\D)', answer1)
            example_num_list = [x for x in result if x]
            answer2 = []
            for example_num_list_element in example_num_list:
                if (example_num_list_element.isdigit()):
                    num_list = list(example_num_list_element)
                    random_num = ''.join([str(random.randint(0, 9)) for _ in range(len(num_list))])
                    answer2.append(random_num)
                elif example_num_list_element.isalpha():
                    alpha_list = list(example_num_list_element)
                    random_alpha = ''.join([str(random.choice(string.ascii_letters)) for _ in range(len(alpha_list))])
                    answer2.append(random_alpha)
                else:
                    answer2.append(example_num_list_element)
            answer2 = ''.join(answer2)

            single_digits = [char for char in answer1 if char.isdigit()]
            single_alpha = [char for char in answer1 if char.isalpha()]
            # 随机选择一个数字字符
            if len(single_digits) != 0:
                digit_to_replace = random.choice(single_digits)
                new_digit = str(random.randint(0, 9))
                # 替换第一个匹配的数字字符
                answer3 = answer1.replace(digit_to_replace, str(new_digit), 1)
            else:
                answer3= answer1
            if len(single_alpha)>1:
                alpha_to_replace = random.choice(single_alpha)
                new_alpha = str(random.choice(string.ascii_letters))
                # 替换第一个匹配的字母
                answer3 = answer1.replace(alpha_to_replace, str(new_alpha), 1)
            question1=f"Does the {key} in the picture say {answer1}? only return the answer using yes or no"
            question2=f"Does the {key} in the picture say {answer2}? only return the answer using yes or no"
            question3=f"Does the {key} in the picture say {answer3}? only return the answer using yes or no"

            yes_or_no_meta_datas=[
                {
                    #"id":val["id"],
                    "type":"same_answer",
                    "question":question1,
                    "answer":"yes",
                },
                {
                    #"id": val["id"],
                    "type": "random_answer",
                    "question": question2,
                    "answer" : "no",
                },
                {
                    #"id": val["id"],
                    "type": "single_diff_answer",
                    "question": question3,
                    "answer" : "no",
                }
            ]
        yes_or_no_data[image_name]=yes_or_no_meta_datas
        yes_or_no_datas.append(yes_or_no_data)

    with open(yes_or_no_save_result_path, 'w', encoding='utf-8') as f:
        json.dump(yes_or_no_datas, f, indent=4, ensure_ascii=False)

    return

#模型回答
def get_y_or_n_result(model_predict_save_result_path,yes_or_no_save_result_path):
    with open(model_predict_save_result_path, 'r', encoding='utf-8') as f:
        datas = json.load(f)
    acc = [0,0,0]
    total = [0,0,0]
    for data in datas:
        image_name, meta_datas = next(iter(data.items()))
        for val_index in range(len(meta_datas)):
            val=meta_datas[val_index]
            total[val_index] += 1
            if val['answer'] in val['model_prediction'].lower():
                acc[val_index] += 1
    percentage = [(a / t) * 100 if t > 0 else 0 for a, t in zip(acc, total)]
    formatted_percentage = [f"{p:.2f}%" for p in percentage]

    # 构建结果数据
    result_data = {
        "yes_or_no_accuracy": formatted_percentage,  # 每个类别的准确率
        "yes_or_no_acc": acc,  # 每个类别的正确数
        "total": total,  # 每个类别的总数
        "model_predict_path": model_predict_save_result_path,  # 模型预测路径
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # 当前日期和时间
    }

    with open(yes_or_no_save_result_path, 'a', encoding='utf-8') as f:
        json.dump(result_data, f, indent=4, ensure_ascii=False)

    print("==================levenshtein====================")
    print(f"yes or no results : {formatted_percentage}")
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script for processing and saving results.")
    parser.add_argument('--label_path', type=str, required=True, help="图片的问题json路径.")
    parser.add_argument('--image_root_path', type=str, required=True, help="图片的路径.")
    parser.add_argument('--model_predict_save_result_path', type=str, required=True,
                        help="模型回答保存的路径.")
    parser.add_argument('--metric_save_result_path', type=str, required=True, help="指标保存路径.")
    parser.add_argument('--model_predict_flag', type=str, required=True, help="是否需要模型进行预测，如果模型以及预测了，可以写no")
    parser.add_argument('--yes_or_no_model_predict_flag', type=str, required=True, help="是否需要yes_or_no结果")
    parser.add_argument('--yes_or_no_save_result_path', type=str, required=True, help="构造的yes_or_no数据集保存的位置.")
    parser.add_argument('--url', type=str, required=True, help="模型的url.")
    parser.add_argument('--types', type=str, required=True, help="benchmark的任务种类.")

    args = parser.parse_args()
    label_path = args.label_path
    image_root_path = args.image_root_path
    model_predict_save_result_path = args.model_predict_save_result_path
    metric_save_result_path=args.metric_save_result_path
    model_predict_flag = args.model_predict_flag
    yes_or_no_model_predict_flag = args.yes_or_no_model_predict_flag
    yes_or_no_save_result_path = args.yes_or_no_save_result_path
    url = args.url
    types = args.types

    os.makedirs(os.path.dirname(model_predict_save_result_path), exist_ok=True)
    os.makedirs(os.path.dirname(metric_save_result_path), exist_ok=True)
    os.makedirs(os.path.dirname(yes_or_no_save_result_path), exist_ok=True)

    if model_predict_flag == "yes":
        # 访问模型生成回答
        get_model_predictions(label_path, model_predict_save_result_path, types)

    if types == "sentiment":
        emotion_acc_caculate(model_predict_save_result_path, metric_save_result_path)

    else:
        acc_caculate(model_predict_save_result_path, metric_save_result_path)
        Levenshtein_caculate(model_predict_save_result_path, metric_save_result_path)

        if yes_or_no_model_predict_flag == "yes":
            if not os.path.isfile(yes_or_no_save_result_path):
                # 构造yes or no
                get_y_or_n_answer(label_path, yes_or_no_save_result_path)

            # 访问模型生成回答
            model_predict_path_yes_or_no = os.path.join(os.path.dirname(model_predict_save_result_path),
                                                        types + "yes_or_no_model_predict.json")
            if not os.path.isfile(model_predict_path_yes_or_no):
                get_model_predictions_yes_or_no(yes_or_no_save_result_path, model_predict_path_yes_or_no)
                get_y_or_n_result(model_predict_path_yes_or_no, metric_save_result_path)
            else:
                model_predict_path_yes_or_no = os.path.join(os.path.dirname(model_predict_save_result_path),
                                                            types + "yes_or_no_model_predict.json")
                get_y_or_n_result(model_predict_path_yes_or_no, metric_save_result_path)



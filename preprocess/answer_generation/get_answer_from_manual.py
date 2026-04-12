# -*- coding: utf-8 -*-
import json
import os.path
import random
import argparse
import re
parser = argparse.ArgumentParser(description="random_and_rule_construction_data")
parser.add_argument('--original_ocr_answer_file', type=str, required=True, help="原始的回答图片，例如OCR识别的图片")
parser.add_argument('--save_construction_folder', type=str, required=True, help="构造数据的保存路径")
parser.add_argument('--data_name', type=str, required=True, help="数据集名称")
parser.add_argument('--data_total_name', type=str, required=True, help="数据总的数量")

args = parser.parse_args()


class AnswerGeneration:
    @staticmethod
    def get_special_character(data_name):
        question_character_maps={
            "Purchase Order No.":"A",
            "IDCard_en":"-",
            "express_number":"",
            "IDCard":"",
            "销售方纳税人识别号":"T",
            "购买方纳税人识别号":"",
        }
        return question_character_maps.get(data_name)
    @staticmethod
    def list_special_character_to_new_num(dataset_name,data_list,question):
        if(dataset_name=="receipts_en"):
            return "A"+"".join(data for data in data_list)
        elif(dataset_name=="IDCard_en"):
            return "-".join(data for data in data_list)
        elif(dataset_name=="receipts_zh"):
            if(question=="购买方纳税人识别号"):
                return "".join(data for data in data_list)
            else:
               return "".join(data for data in data_list)+"T"
        else:
            return "".join(data for data in data_list)
    def __init__(self, original_answer_file,data_name):
        with open(original_answer_file, "r", encoding="utf-8") as file:
            self.original_answers = json.load(file)
        self.unique_answers =set() #用于回答去重
        for answer in self.original_answers:
            self.unique_answers.add(answer['answer'])

        self.data_name=data_name

        self.special_character=self.get_special_character(self.data_name)

    #判断生成的答案是否唯一
    def check_unique_answers(self,data):
        if data['answer'] in self.unique_answers:
            return False
        else:
            self.unique_answers.add(data['answer'])
            return True

    def generate_continuous_number_answer(self,generate_num):
        # 遍历种子数据集发现question个数
        questions = {}
        for data in self.original_answers:
            questions[data['question']] = data['answer']
        rule_construction = []
        generate_num=generate_num/len(questions)
        for question, example_num in questions.items():
            #每个question，就去候选集里挑一个来构造
            filtered_items = [item for item in self.original_answers if item['question'] == question]
            i=0
            while i < generate_num:
                selected_item = random.choice(filtered_items)
                result = re.split(r'(\D)', selected_item['answer'])
                # 移除空字符串（如果有）
                example_num_list = [x for x in result if x]
                #print(example_num_list)
                new_generate_num = []
                for example_num_list_element in example_num_list:
                    if example_num_list_element.isdigit() and len(example_num_list_element)>1:
                        num_list=list(example_num_list_element)
                        answer_len = len(num_list)
                        for j in range(random.randint(1,3)):
                            index = random.randint(0, len(num_list)-1)
                            repeat_count = random.randint(2, answer_len//2)
                            selected_digit = num_list[index]
                            replacement = selected_digit * repeat_count
                            num_list[index] = replacement
                        result = ''.join(num_list)
                        result = result[:answer_len]
                        new_generate_num+=result
                    else:
                        new_generate_num+=example_num_list_element
                #print(new_generate_num)
                new_answer = {
                    "question": question,
                    "answer": "".join(new_generate_num),
                    "answer_source": "rule_construction"
                }
                if self.check_unique_answers(new_answer):
                    rule_construction.append(new_answer)
                    i += 1
                    #print(new_answer['answer'])
        self.original_answers += rule_construction
        return rule_construction

    def generate_Answer_from_random(self,generate_num):
        #遍历种子数据集发现question个数
        questions={}
        for data in self.original_answers:
            questions[data['question']]=data['answer']
        random_construction=[]

        need_generate_num = (generate_num - len(self.original_answers))/len(questions)
        for question,example_num in questions.items():
            result = re.split(r'(\D)', example_num)
            # 移除空字符串（如果有）
            example_num_list = [x for x in result if x]
            #print(example_num_list)
            i=0
            while(i<need_generate_num):
                new_generate_num = []
                for example_num_list_element in example_num_list:
                    if(example_num_list_element.isdigit()):
                        #print(type(example_num_list_element))
                        num_list=list(example_num_list_element)
                        random_num=''.join([str(random.randint(0,9)) for _ in range(len(num_list))])
                        new_generate_num.append(random_num)
                    else:
                        new_generate_num.append(example_num_list_element)
                new_answer={
                    "question":question,
                    "answer": ''.join(new_generate_num),
                    "answer_source":"random_construction"
                }
                if self.check_unique_answers(new_answer):
                    random_construction.append(new_answer)
                    i+=1

        self.original_answers+=random_construction
        return random_construction

    def generate_Confused_digit_answer(self, generate_num, generate_num_length=None):
        questions = {}
        for data in self.original_answers:
            questions[data['question']] = data['answer']
        random_construction = []
        for question, example_num in questions.items():
            result = re.split(r'(\D)', example_num)
            example_num_list = [x for x in result if x]
            i = 0
            while (i < generate_num):
                i += 1
                for example_num_list_element in example_num_list:

                    if (example_num_list_element.isdigit()):
                        new_data = []
                        # 容易混淆的数字对列表
                        confusing_digit_pairs = [
                            (0, 6), (0, 8),
                            (1, 2), (1, 7),
                            (2, 3),
                            (3, 8),
                            (4, 9),
                            (5, 6), (5, 9),
                            (6, 9)
                        ]
                        # 生成包含混淆数字的随机组合
                        combinations = set()
                        while (len(combinations) < generate_num):
                            combination = ''.join(str(random.choice(random.choice(confusing_digit_pairs))) for _ in
                                                  range(generate_num_length))
                            if self.data_name == "receipts_en":
                                combination = "A" + combination
                            combinations.add(combination)
            self.modified_answers = self.modified_answers | combinations
            return list(combinations)

    def save_answers_datasets(self,data,save_path):
        data=data[:1000]
        with open(save_path, "w", encoding="utf-8") as json_file:
            json.dump(data, json_file, ensure_ascii=False, indent=4)

    def get_modified_answer(self):
        return self.modified_answers

if __name__ == '__main__':
    #生成数据集的种子数据
    original_ocr_answer_file=args.original_ocr_answer_file
    #数据集保存的文件夹
    save_construction_folder=args.save_construction_folder
    #数据集的名称
    data_name=args.data_name
    #数据集数量的大小
    data_total_name=int(args.data_total_name)

    answergeneration=AnswerGeneration(original_ocr_answer_file,data_name)

    #构造随机数据，加上ocr  要20% ,保存到random_construction.json文件
    random_dataset=answergeneration.generate_Answer_from_random(int(data_total_name*0.2))
    answergeneration.save_answers_datasets(random_dataset,os.path.join(save_construction_folder,"random_construction.json"))

    # # #构造混淆数据，占总比例 20%，保存到Obfuscating_construction.json文件
    # answergeneration.generate_Confused_digit_answer(int(data_total_name*0.2))
    # answergeneration.save_modified_answers(os.path.join(save_construction_folder, "random_construction.json"))

    # # #规则替换，占总比例80% 保存到rule_construction.json文件
    construction_dataset=answergeneration.generate_continuous_number_answer(int(data_total_name*0.8))
    answergeneration.save_answers_datasets(construction_dataset,os.path.join(save_construction_folder, "rule_construction.json"))

    #把上述三个文件加上ocr_json文件合在一起。
    answergeneration.save_answers_datasets(answergeneration.original_answers,
                                           os.path.join(save_construction_folder, "construction.json"))


#构造docvqa的答案
from faker import Faker

import json
import random
# 文件路径
file_path = "/data/KIE/answer/all2.jsonl"
from datetime import datetime, timedelta
total_datas=[]
# 逐行读取和解析 JSON 文件
with open(file_path, 'r', encoding='utf-8') as file:
    for line in file:
        data = json.loads(line.strip())
        for bbox in data["bbox"]:
            singe_data={}
            singe_data["id"]= data["id"]
            singe_data["filename"]=data["filename"]
            singe_data["bbox"]=bbox
            total_datas.append(singe_data)
dataset=set()
construct_datas=[]
for singe_data in total_datas:
    data_type=singe_data["bbox"]['label']
    data_type_split=data_type.split("__")

    dataset.add(data_type_split[-1])
    #print(dataset)
    answers = set()

    while (len(answers) < 100):
        #print(data_type_split)
        if(data_type_split[-1]).isdigit():
            number_len=int(data_type_split[-1])
            def generate_random_number(k):
                # 生成一个 k 长度的数字字符串
                return ''.join(random.choices('0123456789', k=k))
            answers.add(generate_random_number(number_len))

            #print(answers)
        elif data_type_split[-1]=="time":
            now = datetime.now()
            random_days = random.randint(0, 365 * 10)  # 随机生成天数
            random_seconds = random.randint(0, 24 * 3600 - 1)  # 随机生成秒数
            random_time = now - timedelta(days=random_days, seconds=random_seconds)
            # 转换为指定格式的字符串
            formatted_time = random_time.strftime("%Y-%m-%d %H:%M:%S")
            answers.add(formatted_time)
        elif data_type_split[-1]=="chname":
            fake = Faker('zh_CN')
            answers.add(fake.name())
        elif data_type_split[-1]=="name":
            fake = Faker()
            answers.add(fake.name())
        elif data_type_split[-1] == "email":
            fake = Faker()
            answers.add(fake.email())
        elif data_type_split[-1] == "address":
            if data_type_split[0]=="COMPANY":
                fake = Faker()
                answers.add(fake.company())
            elif data_type_split[0]=="DEPARTMENT":
                fake = Faker()
                # 自定义英文部门词汇
                departments = [
                    "Human Resources", "Finance", "Sales", "Marketing", "Production",
                    "Research and Development", "Quality Assurance", "Procurement",
                    "Customer Service", "Information Technology", "Data Analysis",
                    "Operations", "Public Relations", "Legal", "Administration"
                ]
                answers.add(fake.company() + " " + random.choice(departments) + " Department")
            elif data_type_split[0] == "FROM":
                fake = Faker()
                answers.add(fake.city())
            elif data_type_split[0] == "学校":
                # 地域列表
                regions = ["北京", "上海", "广州", "深圳", "杭州", "南京", "武汉", "成都", "西安", "重庆"]
                # 学校类型列表
                types = ["第一", "第二", "实验", "科技", "未来", "希望", "国际", "育才", "光明", "现代"]
                # 后缀列表
                suffixes = ["学校", "中学", "小学", "职业学校", "技术学校","大学","中专"]
                region = random.choice(regions)
                type_ = random.choice(types)
                suffix = random.choice(suffixes)
                answers.add(f"{region}{type_}{suffix}")
            elif data_type_split[0] =="E-Mail_Address":
                fake = Faker()
                answers.add(fake.email())
        elif data_type_split[-1] =="E-Mail_Address_address":
            fake = Faker()
            answers.add(fake.email())
        else:
            raise ValueError(f"{data_type_split[-1]}")
    answers=list(answers)
    for answer in answers:
        construct_data = {}
        construct_data["id"]=singe_data["id"]
        construct_data["filename"]=singe_data["filename"]
        construct_data["label"]=data_type
        construct_data["question"]=data_type_split[0]
        construct_data["answer"]=answer

        construct_datas.append(construct_data)


with open("/data/KIE/answer/docvqa/construction.json","w",encoding="utf-8") as f:
    json.dump(construct_datas, f, ensure_ascii=False, indent=4)
print(construct_datas)




# -*- coding: utf-8 -*-
import json
import argparse

import json
import random
import os

# 设置随机数种子以确保结果可复现
random.seed(42)



def load_and_sample_data(json_paths,radios:list, target_total=1000):
    # 用于存储所有挑选出的数据
    combined_data = []

    for index in range(len(json_paths)):
        path=str(json_paths[index])
        radio=radios[index]
        #print(path)
        # 读取 JSON 文件
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # 假设 JSON 文件中有 'data' 键，且值是一个列表
            if isinstance(data, list):
                # 随机抽取 1/3 数据
                sample = random.sample(data, int(radio))
                combined_data.extend(sample)
            else:
                print("error")

    return combined_data

def save_to_json(output_path, merged_data):
    """
    将合并后的数据保存到新的 JSON 文件。

    :param output_path: 输出文件路径
    :param merged_data: 合并后的数据
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, ensure_ascii=False, indent=4)
    print(f"Data successfully saved to {output_path}")


def main():
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description="Merge multiple JSON files")
    parser.add_argument('json_paths', nargs='+', help="Paths to the JSON files to merge")
    parser.add_argument('--radios', nargs='*', default=[], help="radios")
    parser.add_argument('--output', '-o', default='merged_output.json',
                        help="Path to save the merged output (default: 'merged_output.json')")

    # 解析命令行参数
    args = parser.parse_args()

    # 合并 JSON 文件
    merged_data = load_and_sample_data(args.json_paths,args.radios)

    # 保存合并后的数据
    save_to_json(args.output, merged_data)


if __name__ == "__main__":
    main()

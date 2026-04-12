import json

# ===================== 路径配置 =====================
INPUT_WRONG_JSON = "results/semana_finetuning_wrong_3b.json"
OUTPUT_JSON = "dataset/semana_finetuning_easythinking_3b.json"

def main():
    # 1. 读取错误样本JSON
    with open(INPUT_WRONG_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"✅ 读取到 {len(data)} 个需要转换的样本")

    new_data = []
    for item in data:
        conversations = item.get("conversations", [])
        images = item.get("images", [])
        
        problem = ""
        answer = ""
        
        # 提取问题和完整回答
        for conv in conversations:
            if conv.get("from") == "human":
                problem = conv.get("value", "")  # 问题
            elif conv.get("from") == "gpt":
                answer = conv.get("value", "")   # 完整回答（带thinking和answer标签）
        
        # 构建新格式
        new_item = {
            "problem": problem,
            "answer": answer,  # 完整保留所有标签内容
            "images": images
        }
        new_data.append(new_item)

    # 2. 保存为新格式JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(new_data, f, ensure_ascii=False, indent=2)

    # 3. 输出结果
    print("=" * 70)
    print("✅ 格式转换完成！")
    print(f"📄 输出文件路径：{OUTPUT_JSON}")
    print(f"🔢 总样本数量：{len(new_data)}")
    print("✅ answer 字段已完整保留 <thinking> + <answer> 内容")
    print("=" * 70)

if __name__ == "__main__":
    main()
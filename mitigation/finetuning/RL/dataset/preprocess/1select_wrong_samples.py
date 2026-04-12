import json
import re
from pathlib import Path

# ===================== 配置路径（直接使用你的路径）=====================
JSON_FILE_PATH = "results/semana/2qwen2.5_3b_SFT_easythinking_pred.json"
OUTPUT_TXT_PATH = "results/wrong_samples_3b.txt"

# 正则表达式：精准提取 <answer> 标签内的内容
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def extract_model_answer(pred_str: str) -> str:
    """从model_prediction中提取answer文本，去除首尾空白"""
    match = ANSWER_PATTERN.search(pred_str)
    if not match:
        return ""
    return match.group(1).strip()


def main():
    # 1. 读取JSON文件
    try:
        with open(JSON_FILE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"读取JSON文件失败：{e}")
        return

    total_samples = 0  
    wrong_samples = 0  
    wrong_image_paths = []  

    # 2. 遍历所有样本
    for item in data:
        for img_name, pred_list in item.items():
            for pred in pred_list:
                total_samples += 1
                right_ans = pred.get("Right Answer", "").strip()
                model_pred = pred.get("model_prediction", "")
                model_ans = extract_model_answer(model_pred)


                if model_ans != right_ans:
                    wrong_samples += 1
                    wrong_image_paths.append(img_name)

    # 3. 计算正确率
    correct_samples = total_samples - wrong_samples
    accuracy = correct_samples / total_samples * 100 if total_samples > 0 else 0.0

    # 4. 将错误图片路径写入txt文件
    with open(OUTPUT_TXT_PATH, "w", encoding="utf-8") as f:
        for path in wrong_image_paths:
            f.write(path + "\n")

    # 5. 打印统计结果
    print("=" * 50)
    print(f"✅ 总样本数量：{total_samples}")
    print(f"❌ 错误样本数量：{wrong_samples}")
    print(f"🎯 模型总正确率：{accuracy:.2f}%")
    print(f"📄 错误图片路径已保存至：{OUTPUT_TXT_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    main()
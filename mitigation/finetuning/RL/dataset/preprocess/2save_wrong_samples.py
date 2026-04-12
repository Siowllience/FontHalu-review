import json

# ===================== 路径配置 =====================
WRONG_TXT_PATH = "results/wrong_samples_3b.txt"
DATASET_JSON_PATH = "dataset/semana_finetuning_easythinking.json"
OUTPUT_JSON_PATH = "results/semana_finetuning_wrong_3b.json"

# 正确前缀（数据集里真实路径是：dataset/images/xxx.png）
IMAGE_PREFIX = "dataset/images/"

def main():
    # 1. 读取错误图片文件名
    with open(WRONG_TXT_PATH, "r", encoding="utf-8") as f:
        wrong_img_names = [line.strip() for line in f if line.strip()]
    print(f"✅ 读取到 {len(wrong_img_names)} 个错误图片")

    # 2. 拼接成【数据集里真实存在的路径】
    wrong_full_paths = [IMAGE_PREFIX + img for img in wrong_img_names]
    wrong_path_set = set(wrong_full_paths)

    # 3. 读取数据集
    with open(DATASET_JSON_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # 4. 筛选匹配样本
    wrong_samples = []
    for sample in dataset:
        images = sample.get("images", [])
        # 只要有一张图在错误列表里就保留
        for img_path in images:
            if img_path in wrong_path_set:
                wrong_samples.append(sample)
                break

    # 5. 保存结果
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(wrong_samples, f, ensure_ascii=False, indent=2)

    # 6. 输出结果
    print("=" * 70)
    print(f"📂 原始数据集样本数：{len(dataset)}")
    print(f"❌ 成功筛选出错误样本数：{len(wrong_samples)}")
    print(f"✅ 已保存到：{OUTPUT_JSON_PATH}")
    print("=" * 70)

if __name__ == "__main__":
    main()
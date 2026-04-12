import json

# ====================== 手动配置区（已为你填好，直接运行）======================
# 原始输入文件路径
INPUT_PATH = "dataset/semana_finetuning_easythinking_3b.json"

# 输出训练集路径
TRAIN_OUTPUT = "dataset/semana_finetuning_easythinking_3b_train.json"

# 输出验证集路径
VAL_OUTPUT = "dataset/semana_finetuning_easythinking_3b_val.json"

# 每隔多少个样本选 1 个到 val（9:1 固定填 9）
SELECT_INTERVAL = 9
# ===========================================================================

# 1. 读取原始JSON数据
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

total_samples = len(data)
train_list = []
val_list = []

# 2. 均匀拆分：每9个训练 + 1个验证
for index, sample in enumerate(data):
    # 规则：第10、20、30...个样本放入验证集
    if (index + 1) % (SELECT_INTERVAL + 1) == 0:
        val_list.append(sample)
    else:
        train_list.append(sample)

# 3. 保存训练集
with open(TRAIN_OUTPUT, "w", encoding="utf-8") as f:
    json.dump(train_list, f, ensure_ascii=False, indent=2)

# 4. 保存验证集
with open(VAL_OUTPUT, "w", encoding="utf-8") as f:
    json.dump(val_list, f, ensure_ascii=False, indent=2)

# 5. 输出核对信息
print("="*50)
print(f"原始总样本数：{total_samples}")
print(f"训练集样本数：{len(train_list)}")
print(f"验证集样本数：{len(val_list)}")
print(f"数量校验（训练+验证=原始）：{len(train_list)+len(val_list) == total_samples}")
print("="*50)
print("✅ 拆分完成！文件已保存至对应路径")
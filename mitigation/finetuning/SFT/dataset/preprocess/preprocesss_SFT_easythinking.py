import json
import os
from tqdm import tqdm
from datetime import datetime

# ===================== 核心配置 ======================
INPUT_JSON_PATH = "dataset/semana_label.json"
OUTPUT_JSON_PATH = "dataset/semana_finetuning_easythinking.json"
IMAGE_ROOT_DIR = "dataset/images"

# ===================== 统一 Prompt 模板 ======================
PROMPT_TEMPLATE = """<image>What’s the {key} in the image? Only return the {key}."""

# ===================== Thinking 模板（Task + Key-aware） ======================
THINKING_TEMPLATES = {

    "highlight": """<thinking>
The highlighted text indicates the valid information for the {key}.
</thinking>""",

    "cover": """<thinking>
The visible text covering the original content indicates the final information for the {key}.
</thinking>""",

    "line": """<thinking>
The crossed-out text should be ignored and the rewritten text indicates the valid {key}.
</thinking>""",

    "empty": """<thinking>
The {key} can be directly read from the image.
</thinking>"""
}

# ===================== Answer 模板 ======================
ANSWER_TEMPLATE = """<answer>{right_answer}</answer>"""

# ===================== 工具函数 ======================
def write_log(content, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {content}")

def validate_image_path(image_name):
    image_path = os.path.join(IMAGE_ROOT_DIR, image_name)
    if not image_name.lower().endswith(".png"):
        write_log(f"图片 {image_name} 非PNG格式，可能无效", level="WARNING")
    return os.path.abspath(image_path)

# ===================== 核心处理逻辑 ======================
def process_semana_to_llamafactory():
    write_log("开始读取输入JSON文件...")
    try:
        with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
            input_data = json.load(f)
        write_log(f"✅ 读取成功，输入样本总数：{len(input_data)}")
    except Exception as e:
        write_log(f"❌ 读取输入JSON失败：{e}", level="ERROR")
        return

    finetuning_data = []
    empty_task_count = 0  # 改为统计空task数量（不再跳过）
    invalid_sample_count = 0

    for sample_idx, sample in tqdm(
        enumerate(input_data),
        total=len(input_data),
        desc="构造 Task-aware thinking 数据"
    ):
        try:
            if not isinstance(sample, dict) or len(sample) == 0:
                invalid_sample_count += 1
                continue

            image_name = list(sample.keys())[0]
            details = sample[image_name]
            if not details or not isinstance(details, list):
                invalid_sample_count += 1
                continue

            core = details[0]

            task = core.get("Task", "").strip().lower()
            key = core.get("Key", "").strip()
            right_answer = str(core.get("Right Answer", "")).strip()

            # 必须校验 key 和 right_answer 不能为空
            if not key or not right_answer:
                invalid_sample_count += 1
                continue

            # ===================== 核心修改：处理空task =====================
            if not task:
                empty_task_count += 1
                thinking = THINKING_TEMPLATES["empty"].format(
                    key=key,
                    right_answer=right_answer
                )
            else:
                # 非空task走原有逻辑
                if task not in THINKING_TEMPLATES:
                    invalid_sample_count += 1
                    continue
                thinking = THINKING_TEMPLATES[task].format(
                    task=task,
                    key=key,
                    right_answer=right_answer
                )

            # 构造统一 Prompt
            prompt = PROMPT_TEMPLATE.format(key=key)

            # 构造结构化的answer部分
            answer = ANSWER_TEMPLATE.format(right_answer=right_answer)

            image_path = validate_image_path(image_name)

            # 组合thinking和answer，形成完整的GPT回复
            gpt_response = f"{thinking}\n{answer}"

            llamafactory_sample = {
                "conversations": [
                    {
                        "from": "human",
                        "value": prompt
                    },
                    {
                        "from": "gpt",
                        "value": gpt_response
                    }
                ],
                "images": [
                    image_path
                ]
            }

            finetuning_data.append(llamafactory_sample)

        except Exception as e:
            write_log(f"样本 {sample_idx} 处理失败：{e}", level="ERROR")
            invalid_sample_count += 1

    write_log("开始保存输出JSON文件...")
    try:
        with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(finetuning_data, f, ensure_ascii=False, indent=2)
        write_log(f"✅ 输出JSON保存成功：{OUTPUT_JSON_PATH}")
    except Exception as e:
        write_log(f"❌ 保存失败：{e}", level="ERROR")

    write_log(
        "\n==================== 处理汇总 ====================\n"
        f"✅ 总生成样本数：{len(finetuning_data)}\n"
        f"📌 空Task处理样本数：{empty_task_count}\n"
        f"⚠️ 无效样本数：{invalid_sample_count}\n"
    )

# ===================== 执行入口 ======================
if __name__ == "__main__":
    process_semana_to_llamafactory()
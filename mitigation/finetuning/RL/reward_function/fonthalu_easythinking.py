# examples/reward_function/format_answer.py

import re
from typing import Any, Dict


# =========================
# Metadata（必须）
# =========================
REWARD_NAME = "format_answer_with_length_and_edit_distance"
REWARD_TYPE = "batch"


# =========================
# 工具函数
# =========================
def extract_thinking(text: str) -> str:
    """
    提取 <thinking>...</thinking>
    """
    if text is None:
        return ""

    m = re.search(r"<thinking>(.*?)</thinking>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def extract_answer(text: str) -> str:
    """
    提取 <answer>...</answer>
    如果不存在则返回空字符串
    """
    if text is None:
        return ""

    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def normalize_text(text: str) -> str:
    """
    OCR 场景 normalize
    """
    return re.sub(r"\s+", "", text)


# =========================
# Format reward
# =========================
def format_reward(response: str) -> float:
    """
    同时存在 <thinking></thinking> 和 <answer></answer> -> 1
    少一个 -> 0.5
    都没有 -> 0
    """

    has_thinking = bool(re.search(r"<thinking>.*?</thinking>", response, re.DOTALL))
    has_answer = bool(re.search(r"<answer>.*?</answer>", response, re.DOTALL))

    if has_thinking and has_answer:
        return 1.0
    elif has_answer:
        return 0.5
    elif has_thinking:
        return 0.1
    else:
        return 0.0


# =========================
# Answer reward（exact match）
# =========================
def answer_reward(pred_ans: str, gt_ans: str) -> float:

    if not pred_ans or not gt_ans:
        return 0.0

    return 1.0 if pred_ans.strip() == gt_ans.strip() else 0.0


# =========================
# Length reward
# =========================
def length_reward(pred_ans: str, gt_ans: str) -> float:
    """
    answer 长度越接近 gt 越好
    """

    pred = normalize_text(pred_ans)
    gt = normalize_text(gt_ans)

    if not pred or not gt:
        return 0.0

    pred_len = len(pred)
    gt_len = len(gt)

    if gt_len == 0:
        return 0.0

    diff = abs(pred_len - gt_len)

    score = max(0.0, 1.0 - diff / gt_len)

    return score


# =========================
# Levenshtein distance
# =========================
def levenshtein_distance(a: str, b: str) -> int:

    if len(a) < len(b):
        return levenshtein_distance(b, a)

    if len(b) == 0:
        return len(a)

    previous_row = list(range(len(b) + 1))

    for i, c1 in enumerate(a):

        current_row = [i + 1]

        for j, c2 in enumerate(b):

            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)

            current_row.append(min(insertions, deletions, substitutions))

        previous_row = current_row

    return previous_row[-1]


# =========================
# Edit distance reward
# =========================
def edit_distance_reward(pred_ans: str, gt_ans: str) -> float:

    pred = normalize_text(pred_ans)
    gt = normalize_text(gt_ans)

    if not pred or not gt:
        return 0.0

    dist = levenshtein_distance(pred, gt)

    max_len = max(len(pred), len(gt))

    if max_len == 0:
        return 0.0

    score = 1.0 - dist / max_len

    return max(0.0, score)


# =========================
# EasyR1 batch reward 主入口
# =========================
def compute_score(
    reward_inputs: list[dict[str, Any]],
) -> list[dict[str, float]]:
    """
    EasyR1 batch reward 接口（兼容 GRPO）

    overall =
        answer
        + 0.1 * format
        + 0.1 * length
        + 0.1 * edit_distance
    """

    scores = []

    for reward_input in reward_inputs:

        response = reward_input["response"]
        ground_truth = reward_input["ground_truth"]

        # 清理标签空格
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", response)
        ground_truth = re.sub(r"\s*(<|>|/)\s*", r"\1", ground_truth)

        # 统一解析
        thinking_text = extract_thinking(response)
        pred_answer = extract_answer(response)
        gt_answer = extract_answer(ground_truth)

        # reward 计算
        f_score = format_reward(response)
        a_score = answer_reward(pred_answer, gt_answer)
        l_score = length_reward(pred_answer, gt_answer)
        e_score = edit_distance_reward(pred_answer, gt_answer)

        overall = (
            a_score
            + 0.1 * f_score
            + 0.1 * l_score
            + 0.1 * e_score
        )

        scores.append(
            {
                "overall": float(overall),
                "accuracy": float(a_score),
                "format": float(f_score),
                "length": float(l_score),
                "edit_distance": float(e_score),
            }
        )

    return scores
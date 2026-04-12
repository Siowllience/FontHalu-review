import json
import argparse
parse = argparse.ArgumentParser(description="get answer from original file")
parse.add_argument("--annotations_path", type=str, required=True, help="Path to annotations directory")
parse.add_argument("--answer_save_path", type=str, required=True, help="Path to save answers")
args = parse.parse_args()

annotations_path = args.annotations_path
answer_save_path = args.answer_save_path

with open(annotations_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
answers = []
for dt in data:
    values = list(dt.values())
    for value in values:
        answer = value[0]['answer']
        print(answer)
        answers.append(answer)
with open(answer_save_path, 'w', encoding='utf-8') as f:
    json.dump(answers, f, indent=4, ensure_ascii=False)
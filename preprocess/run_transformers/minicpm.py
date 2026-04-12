# -*- coding: utf-8 -*-
# test.py
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from fastapi import FastAPI, Form
app = FastAPI()

model = AutoModel.from_pretrained('/data/pretrained_models/models--openbmb--MiniCPM-V-2_6/snapshots/4e4be000cd81feda8b96d14b53f1791b4010b038', trust_remote_code=True,
    attn_implementation='sdpa', torch_dtype=torch.bfloat16) # sdpa or flash_attention_2, no eager
model = model.eval().cuda()
tokenizer = AutoTokenizer.from_pretrained('/data/pretrained_models/models--openbmb--MiniCPM-V-2_6/snapshots/4e4be000cd81feda8b96d14b53f1791b4010b038', trust_remote_code=True)

@app.post("/predict")
async def predict(image_path = Form(...), prompt = Form(...)):
    image = Image.open(image_path).convert('RGB')
    question = prompt
    msgs = [{'role': 'user', 'content': [image, question]}]

    res = model.chat(
        image=None,
        msgs=msgs,
        tokenizer=tokenizer
    )

    return {"output": [res]}
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="random_and_rule_construction_data")
    parser.add_argument('--url', type=str, required=True, help="原始的回答图片，例如OCR识别的图片")
    args = parser.parse_args()
    url = args.url
    without_protocol = url.split("://")[1]
    ip_port = without_protocol.split("/")[0]
    ip, port = ip_port.split(":")
    import uvicorn

    uvicorn.run(app, host=ip, port=port)
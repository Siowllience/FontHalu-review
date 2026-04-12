# -*- coding: utf-8 -*-
import requests
from PIL import Image
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration
from fastapi import FastAPI, Form
app = FastAPI()

model_id = "/data/pretrained_models/llava-1.5-7b-hf"
model = LlavaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
).to(0)

processor = AutoProcessor.from_pretrained(model_id)

@app.post("/predict")
async def predict(image_path = Form(...), prompt = Form(...)):
    conversation = [
        {

          "role": "user",
          "content": [
              {"type": "text", "text": prompt},
              {"type": "image"},
            ],
        },
    ]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    raw_image = Image.open(image_path)
    inputs = processor(images=raw_image, text=prompt, return_tensors='pt').to(0, torch.float16)
    output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    res=processor.decode(output[0][2:], skip_special_tokens=True)
    assistant_content = res.split("ASSISTANT:")[1].strip()
    return {"output": [assistant_content]}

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
from fastapi import FastAPI, Form
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import os
#from prompt import prompt_to_name, name_to_prompt
import base64
app = FastAPI()
import io
from PIL import Image
# Load the model and processor at startup
model_path="/data/pretrained_models/qwen/Qwen2-VL-7B-Instruct"
#model_path="/home/jovyan/work_vol125/models/yd_4578_ch350"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.float16, device_map="auto"
)
min_pixels=256*28*28
max_pixels=1280*28*28
processor = AutoProcessor.from_pretrained(model_path,min_pixels=min_pixels,max_pixels=max_pixels)

@app.post("/predict")
async def predict(image_path = Form(...), prompt = Form(...)):
    # image_base64=base64.b64decode(image_path)
    # img_bytes=io.BytesIO(image_base64)
    image_path=Image.open(image_path)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    print(len(image_inputs))
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")
    # Generate output
    generated_ids = model.generate(**inputs, max_new_tokens=4096)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return {"output": output_text}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="random_and_rule_construction_data")
    parser.add_argument('--url', type=str, required=True, help="原始的回答图片，例如OCR识别的图片")
    args = parser.parse_args()
    url=args.url
    without_protocol = url.split("://")[1]
    ip_port = without_protocol.split("/")[0]
    ip, port = ip_port.split(":")
    import uvicorn
    uvicorn.run(app, host=ip, port=int(port))
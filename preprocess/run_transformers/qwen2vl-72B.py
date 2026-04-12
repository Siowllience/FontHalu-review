model_file="/data/pretrained_models/qwen/Qwen2-VL-7B-Instruct"

port=5101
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
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_file, torch_dtype=torch.float16, device_map="auto"
)
min_pixels=256*28*28
max_pixels=1280*28*28
processor = AutoProcessor.from_pretrained(model_file,min_pixels=min_pixels,max_pixels=max_pixels)

@app.post("/predict")
async def predict(image_path = Form(...), prompt = Form(...)):

    image_base64=base64.b64decode(image_path)
    img_bytes=io.BytesIO(image_base64)
    image_path=Image.open(img_bytes)
    # Process image and question
    # print(type(image_path))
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
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=port)
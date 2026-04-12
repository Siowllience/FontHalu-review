from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration
import torch
from PIL import Image
import requests
from fastapi import FastAPI, Form
app = FastAPI()
cache_dir="/data/pretrained_models"
model = InstructBlipForConditionalGeneration.from_pretrained("Salesforce/instructblip-vicuna-7b",cache_dir=cache_dir)
processor = InstructBlipProcessor.from_pretrained("Salesforce/instructblip-vicuna-7b",cache_dir=cache_dir)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


@app.post("/predict")
async def predict(image_path = Form(...), prompt = Form(...)):
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

        outputs = model.generate(
                **inputs,
                do_sample=False,
                num_beams=5,
                max_length=256,
                min_length=1,
                top_p=0.9,
                repetition_penalty=1.5,
                length_penalty=1.0,
                temperature=1,
        )
        generated_text = processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()
        return {"output": generated_text}
        #print(generated_text)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5101)
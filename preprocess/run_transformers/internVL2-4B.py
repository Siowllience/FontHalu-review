# -*- coding: utf-8 -*-

from lmdeploy import pipeline, TurbomindEngineConfig
from lmdeploy.vl import load_image
import asyncio
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from fastapi import FastAPI, Form
app = FastAPI()
from asyncio import to_thread
import io
from PIL import Image

model_path="/data/pretrained_models/InternVL2-4B"
pipe = pipeline(model_path, backend_config=TurbomindEngineConfig(session_len=8192))


@app.post("/predict")
async def predict(prompt = Form(...),image_path = Form(...)):
    response = await to_thread(pipe, (prompt, image_path))
    return {"output": [response.text]}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="random_and_rule_construction_data")
    parser.add_argument('--url', type=str, required=True, help="原始的回答图片，例如OCR识别的图片")
    args = parser.parse_args()
    url = args.url
    without_protocol = url.split("://")[1]
    ip_port = without_protocol.split("/")[0]
    ip, port = ip_port.split(":")


    async def main():
        import uvicorn
        config = uvicorn.Config(app, host=ip, port=int(port))
        server = uvicorn.Server(config)
        await server.serve()


    asyncio.run(main())
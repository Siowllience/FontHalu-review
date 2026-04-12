import cv2
import numpy as np
from collections import Counter

def get_dominant_color(image_path):
    # 读取图像
    image = cv2.imread(image_path)
    # 转换为RGB颜色空间
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # 将图像重塑为二维数组，每行一个像素的颜色值
    pixels = image.reshape(-1, 3)
    # 将颜色值元组化以便计数
    pixels = [tuple(pixel) for pixel in pixels]
    # 统计每种颜色的出现次数
    color_counts = Counter(pixels)
    # 找到出现次数最多的颜色
    dominant_color = color_counts.most_common(1)[0][0]
    return dominant_color

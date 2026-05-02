import base64, io
from PIL import Image, ImageEnhance
import numpy as np

MIN_WIDTH, MIN_HEIGHT, MAX_SIZE_MB = 300, 300, 5

def preprocess_image(image_base64: str) -> tuple:
    try:
        img = Image.open(io.BytesIO(base64.b64decode(image_base64)))
    except Exception:
        return "", "图片解码失败，请重新上传"
    w, h = img.size
    if w < MIN_WIDTH or h < MIN_HEIGHT:
        return "", f"图片分辨率过低（{w}×{h}），请上传至少 {MIN_WIDTH}×{MIN_HEIGHT} 的图片"
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(1.3)
    img = _auto_white_balance(img)
    img.thumbnail((1024, 1024), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    if len(buf.getvalue()) / (1024*1024) > MAX_SIZE_MB:
        return "", "图片文件过大，请压缩后重试"
    return base64.b64encode(buf.getvalue()).decode("utf-8"), ""

def _auto_white_balance(img):
    arr = np.array(img, dtype=np.float32)
    mean_gray = arr.mean()
    for c in range(3):
        ch_mean = arr[:,:,c].mean()
        if ch_mean > 0:
            arr[:,:,c] = np.clip(arr[:,:,c] * (mean_gray / ch_mean), 0, 255)
    return Image.fromarray(arr.astype(np.uint8))

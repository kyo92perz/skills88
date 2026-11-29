"""Soft photographed-screen finish (v65): low-res softness, slightly washed blacks, light noise, JPEG."""
import numpy as np
from PIL import Image, ImageFilter

def screensoft(src, dst, seed=0, out=(1080, 1350), low=700, blur=0.6, lift=0.035, luma=0.006, chroma=0.003, q=78):
    rng = np.random.default_rng(seed)
    im = Image.open(src).convert('RGB'); w, h = im.size; tw, th = out
    if abs(w / h - tw / th) > 0.01:
        nw = min(w, int(h * tw / th)); nh = min(h, int(w * th / tw)); l = (w - nw) // 2; t = (h - nh) // 2
        im = im.crop((l, t, l + nw, t + nh))
    im = im.resize((low, round(low * th / tw)), Image.BICUBIC).filter(ImageFilter.GaussianBlur(blur)).resize(out, Image.BICUBIC)
    a = np.asarray(im).astype(np.float32) / 255
    a = a * (1 - lift) + lift                                  # washed blacks, like a lit LCD
    n = rng.normal(0, luma, a.shape[:2])[..., None] + rng.normal(0, chroma, a.shape)
    Image.fromarray((np.clip(a + n, 0, 1) * 255).astype(np.uint8)).save(dst, quality=q)
    return dst

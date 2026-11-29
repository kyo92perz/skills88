"""Soft, slightly motion-blurred, low-res night flash phone photo finish (v63)."""
import numpy as np
from PIL import Image, ImageFilter

def nightflash(src, dst, seed=0, out=(1080, 1440), low=640, blur=0.7, motion=4, angle=25, luma=0.011, chroma=0.004, lift=0.018, q=80):
    rng = np.random.default_rng(seed)
    im = Image.open(src).convert('RGB')
    w, h = im.size; tw, th = out
    if abs(w / h - tw / th) > 0.01:                       # centre-crop to the target ratio
        nw = min(w, int(h * tw / th)); nh = min(h, int(w * th / tw)); l = (w - nw) // 2; t = (h - nh) // 2
        im = im.crop((l, t, l + nw, t + nh))
    im = im.resize((low, round(low * th / tw)), Image.BICUBIC).filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im).astype(np.float32) / 255
    if motion > 1:                                        # short directional blur, like a moving hand
        dx, dy = np.cos(np.radians(angle)), np.sin(np.radians(angle)); acc = np.zeros_like(a)
        for k in range(motion):
            s = k - (motion - 1) / 2
            acc += np.roll(a, (int(round(s * dy)), int(round(s * dx))), axis=(0, 1))
        a = acc / motion
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize(out, Image.BICUBIC)
    a = np.asarray(im).astype(np.float32) / 255
    a = a * (1 - lift) + lift * np.array([0.85, 0.9, 1.0])  # slightly lifted bluish blacks
    n = rng.normal(0, luma, a.shape[:2])[..., None] + rng.normal(0, chroma, a.shape)
    Image.fromarray((np.clip(a + n, 0, 1) * 255).astype(np.uint8)).save(dst, quality=q)
    return dst

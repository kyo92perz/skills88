"""Dark low-light front-camera finish (v68): darker, warm brown-orange cast, soft smeared detail, blocky grain, JPEG."""
import numpy as np
from PIL import Image, ImageFilter

def nightselfie(src, dst, seed=0, out=(1080, 1920), low=600, blur=0.7, target=0.20, warm=(1.05, 0.97, 0.84), sat=0.85,
                lift=(0.022, 0.014, 0.010), luma=0.013, chroma=0.006, q=74, crop=None, smooth=0):
    rng = np.random.default_rng(seed)
    im = Image.open(src).convert('RGB')
    if crop: w, h = im.size; im = im.crop(tuple(int(round(v * s)) for v, s in zip(crop, (w, h, w, h))))
    w, h = im.size; tw, th = out
    if abs(w / h - tw / th) > 0.01:
        nw = min(w, int(h * tw / th)); nh = min(h, int(w * th / tw)); l = (w - nw) // 2
        im = im.crop((l, 0, l + nw, nh))
    lh = round(low * th / tw)
    im = im.resize((low, lh), Image.BICUBIC).filter(ImageFilter.GaussianBlur(blur))
    if smooth: im = im.filter(ImageFilter.MedianFilter(smooth))                      # removes gritty speckles from sharp raws
    a = np.asarray(im).astype(np.float32) / 255
    m = float((a @ np.array([0.299, 0.587, 0.114], np.float32)).mean())
    g = float(np.clip(np.log(target) / np.log(max(m, 1e-3)), 1.0, 1.9))      # darken to the target mean, never brighten
    a = a ** g
    y = (a @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    a = (y + (a - y) * sat) * np.array(warm, np.float32)
    a = a * (1 - np.array(lift, np.float32)) + np.array(lift, np.float32)
    a = a + rng.normal(0, luma, a.shape[:2])[..., None] + rng.normal(0, chroma, a.shape)   # grain at low res -> blocky after upscale
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize(out, Image.BICUBIC)
    b = np.asarray(im).astype(np.float32) / 255 + rng.normal(0, 0.004, (th, tw))[..., None]
    Image.fromarray((np.clip(b, 0, 1) * 255).astype(np.uint8)).save(dst, quality=q)
    return dst, round(m, 3), round(g, 2)

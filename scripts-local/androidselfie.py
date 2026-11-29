"""Android front-camera low-light finish (v74), modelled on his own Samsung M23 selfies: watercolour noise-reduction
smear, mild edge sharpening, faint cool-grey haze over the blacks, near-neutral white balance, fine full-res sensor grain."""
import numpy as np
from PIL import Image, ImageFilter

def androidselfie(src, dst, seed=0, out=(1080, 1920), low=760, smear=3, sharpen=70, target=0.215, wb=(0.985, 1.0, 1.035),
                  sat=0.92, lift=(0.030, 0.034, 0.040), luma=0.011, chroma=0.004, q=86, crop=None):
    rng = np.random.default_rng(seed)
    im = Image.open(src).convert('RGB')
    if crop: w, h = im.size; im = im.crop(tuple(int(round(v * s)) for v, s in zip(crop, (w, h, w, h))))
    w, h = im.size; tw, th = out
    if abs(w / h - tw / th) > 0.01:
        nw = min(w, int(h * tw / th)); nh = min(h, int(w * th / tw)); l = (w - nw) // 2
        im = im.crop((l, 0, l + nw, nh))
    im = im.resize((low, round(low * th / tw)), Image.BICUBIC)
    if smear: im = im.filter(ImageFilter.MedianFilter(smear)).filter(ImageFilter.GaussianBlur(0.4))   # NR smear
    im = im.resize(out, Image.BICUBIC)
    if sharpen: im = im.filter(ImageFilter.UnsharpMask(radius=2.0, percent=sharpen, threshold=2))      # phone edge sharpening
    a = np.asarray(im).astype(np.float32) / 255
    m = float((a @ np.array([0.299, 0.587, 0.114], np.float32)).mean())
    g = 1.0 if target is None else float(np.clip(np.log(target) / np.log(max(m, 1e-3)), 0.88, 1.5))    # auto exposure: pulls toward the target mean (target=None keeps the exposure)
    a = a ** g
    y = (a @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    a = (y + (a - y) * sat) * np.array(wb, np.float32)
    a = a * (1 - np.array(lift, np.float32)) + np.array(lift, np.float32)
    ch = np.asarray(Image.fromarray((rng.normal(0, 1, (th // 2, tw // 2, 3)) * 40 + 128).clip(0, 255).astype(np.uint8)).resize(out, Image.BILINEAR)).astype(np.float32)
    a = a + rng.normal(0, luma, (th, tw))[..., None] + (ch - 128) / 40 * chroma
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(dst, quality=q, subsampling=2)
    return dst, round(m, 3), round(g, 2)

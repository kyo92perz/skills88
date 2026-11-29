"""'Real Android snapshot' finish (v77), calibrated on his own Samsung SM-M236B photos: slight softness, phone sharpening,
luminance-dependent sensor noise (strong in the dark areas, weak in the bright ones), slightly blown highlights,
a small hand-held tilt, JPEG. Works for any orientation via out=(w, h)."""
import numpy as np
from PIL import Image, ImageFilter

def androidreal(src, dst, seed=0, out=(1080, 1440), crop=None, angle=0.0, blur=0.6, sharpen=50, gain=1.04,
                n0=0.004, n1=0.024, chroma=0.4, vignette=0.06, q=80):
    rng = np.random.default_rng(seed)
    im = Image.open(src).convert('RGB')
    if crop: im = im.crop(tuple(int(v) for v in crop))                      # pixel box (l, t, r, b)
    w, h = im.size; tw, th = out
    if abs(w / h - tw / th) > 0.01:
        nw = min(w, int(h * tw / th)); nh = min(h, int(w * th / tw)); l = (w - nw) // 2; t = (h - nh) // 2
        im = im.crop((l, t, l + nw, t + nh))
    im = im.resize(out, Image.LANCZOS)
    if angle:                                                               # hand-held tilt, zoomed to hide the corners
        z = 1 + 2.2 * abs(np.sin(np.radians(angle)))
        big = im.resize((round(tw * z), round(th * z)), Image.BICUBIC).rotate(angle, Image.BICUBIC)
        l = (big.width - tw) // 2; t = (big.height - th) // 2; im = big.crop((l, t, l + tw, t + th))
    im = im.filter(ImageFilter.GaussianBlur(blur))
    if sharpen: im = im.filter(ImageFilter.UnsharpMask(radius=1.5, percent=sharpen, threshold=2))
    a = np.asarray(im).astype(np.float32) / 255
    a = a * gain; a = np.where(a > 0.86, 0.86 + (a - 0.86) * 0.55, a)       # highlights roll off / clip a little
    yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
    r2 = ((xx - tw / 2) / (tw / 2)) ** 2 + ((yy - th / 2) / (th / 2)) ** 2
    a = a * (1 - vignette * r2 / 2)[..., None]
    y = (a @ np.array([0.299, 0.587, 0.114], np.float32)).clip(0, 1)
    sig = n0 + n1 * (1 - y) ** 3                                            # measured on his real photos
    def grain(shape):
        g = (rng.normal(0, 1, shape) * 36 + 128).clip(0, 255).astype(np.uint8)
        g = np.asarray(Image.fromarray(g).filter(ImageFilter.GaussianBlur(0.45))).astype(np.float32) - 128
        return g / g.std()
    a = a + (grain((th, tw)) * sig)[..., None]
    cn = np.stack([np.asarray(Image.fromarray(rng.normal(0, 1, (th // 2, tw // 2)).astype(np.float32)).resize((tw, th), Image.BILINEAR)) for _ in range(3)], -1)
    a = a + cn / cn.std() * (sig * chroma)[..., None]
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(dst, quality=q, subsampling=2)
    return dst

"""يقارن طريقة LSB الأولى (stego.py) مع الطريقة الديناميكية (dyn_lsb.py) أمام هجمات متعددة."""
import numpy as np, cv2, skimage.data as sd
import stego
import dyn_lsb as D

PW = "Sana@2026"
MSG = "نص تجريبي للاختبار " * 8

cover = cv2.cvtColor(sd.astronaut(), cv2.COLOR_RGB2BGR)
st_v1 = stego.embed_image(cover, MSG, PW)
st_dy = D.embed_image(cover, MSG, PW)
print(f"السعة: stego.py = {stego.capacity_bytes(cover, PW)} بايت | dyn_lsb = {D.capacity_bytes(cover, PW)} بايت")


def shift(a, k):
    return np.clip(a.astype(np.int16) + k, 0, 255).astype(np.uint8)

def affine(a, gain):
    f = a.astype(np.float32)
    mu = f.mean()
    return np.clip(np.round((f - mu) * gain + mu), 0, 255).astype(np.uint8)

def gamma(a, g):
    f = a.astype(np.float32) / 255.0
    return np.clip(np.round(255 * f ** (1 / g)), 0, 255).astype(np.uint8)

def jpeg(a, q):
    return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)

def noise(a, s):
    f = a.astype(np.float32)
    return np.clip(f + np.random.default_rng(0).normal(0, s, f.shape), 0, 255).astype(np.uint8)

def resize_round(a, s):
    h, w = a.shape[:2]
    small = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


ATTACKS = [
    ("بدون تعديل", lambda a: a),
    ("سطوع +1", lambda a: shift(a, 1)),
    ("سطوع +5", lambda a: shift(a, 5)),
    ("سطوع -5", lambda a: shift(a, -5)),
    ("سطوع +20", lambda a: shift(a, 20)),
    ("سطوع -20", lambda a: shift(a, -20)),
    ("سطوع +30", lambda a: shift(a, 30)),
    ("تباين x1.1", lambda a: affine(a, 1.1)),
    ("تباين x0.9", lambda a: affine(a, 0.9)),
    ("gamma 1.2", lambda a: gamma(a, 1.2)),
    ("JPEG جودة 90", lambda a: jpeg(a, 90)),
    ("ضوضاء غاوسية σ=1", lambda a: noise(a, 1)),
    ("تصغير 0.9 ثم إعادة", lambda a: resize_round(a, 0.9)),
    ("تصغير 0.5", lambda a: cv2.resize(cv2.resize(a, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)),
    ("إزاحة بكسل واحد", lambda a: cv2.copyMakeBorder(a[1:, 1:], 0, 1, 0, 1, cv2.BORDER_REPLICATE)),
]


def ok_direct(fn, img):
    try:
        return fn(img, PW) == MSG
    except ValueError:
        return False

def ok_robust(fn, img):
    try:
        return fn(img, PW)[0] == MSG
    except ValueError:
        return False


print(f"\n{'الهجوم':<22} | {'v1 مباشر':>9} | {'v1 بحث':>7} | {'dyn مباشر':>10} | {'dyn بحث':>8}")
for name, attack in ATTACKS:
    a1 = attack(st_v1)
    ad = attack(st_dy)
    v1_d = ok_direct(stego.extract_image, a1)
    dy_d = ok_direct(D.extract_image, ad)
    v1_r = ok_robust(stego.extract_image_robust, a1) if name.startswith("سطوع") else None
    dy_r = ok_robust(D.extract_image_robust, ad) if name.startswith("سطوع") else None
    f = lambda v: "—" if v is None else ("نعم" if v else "لا")
    print(f"{name:<22} | {f(v1_d):>9} | {f(v1_r):>7} | {f(dy_d):>10} | {f(dy_r):>8}")

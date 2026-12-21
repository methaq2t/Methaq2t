"""يقيس دقة استخراج البتات بعد تعديلات مختلفة على الصورة المُخفى فيها."""
import numpy as np, cv2, skimage.data as sd
import stego

PW, MSG = "Sana@2026", "نص تجريبي للاختبار " * 40

def raw_bits(img, pw):
    """البتات الخام قبل فك التشفير والتحقق (لقياس الدقة حتى لو فشل الاستخراج)"""
    _, chunks = stego._plan(img, pw)
    flat = img.reshape(-1)
    parts = []
    for idx, k in chunks:
        n = idx.shape[1]
        lsb = (flat[idx] & 1).astype(np.int64)
        s = np.bitwise_xor.reduce(lsb * np.arange(1, n + 1), axis=1)
        parts.append(((s[:, None] >> np.arange(k - 1, -1, -1)) & 1).ravel().astype(np.uint8))
    return np.concatenate(parts)

def run(name, attacked, original_bits):
    got = raw_bits(attacked, PW)
    m = min(got.size, original_bits.size)
    acc = (got[:m] == original_bits[:m]).mean() * 100 if m else 0.0
    try:
        ok = stego.extract_image(attacked, PW) == MSG
    except ValueError:
        ok = False
    # البحث عن الإزاحة يعالج تغيّر السطوع فقط، فيُقاس على هجمات السطوع (لتوفير الوقت)
    ok_robust = None
    if name.startswith("سطوع"):
        try:
            ok_robust = stego.extract_image_robust(attacked, PW)[0] == MSG
        except ValueError:
            ok_robust = False
    return name, acc, ok, ok_robust

cover = cv2.cvtColor(sd.astronaut(), cv2.COLOR_RGB2BGR)
stego_img = stego.embed_image(cover, MSG, PW)
orig_bits = np.unpackbits(np.frombuffer(stego._pack(MSG, PW), np.uint8))
H, W = stego_img.shape[:2]
f = stego_img.astype(np.float32)

attacks = [
    ("بدون تعديل", stego_img),
    ("سطوع +1", np.clip(f + 1, 0, 255).astype(np.uint8)),
    ("سطوع +5", np.clip(f + 5, 0, 255).astype(np.uint8)),
    ("سطوع -5", np.clip(f - 5, 0, 255).astype(np.uint8)),
    ("سطوع +20", np.clip(f + 20, 0, 255).astype(np.uint8)),
    ("تباين x1.1", np.clip((f - f.mean()) * 1.1 + f.mean(), 0, 255).astype(np.uint8)),
    ("gamma 1.2", np.round(255 * (f / 255) ** (1 / 1.2)).astype(np.uint8)),
    ("تصغير 0.9 ثم إعادة الحجم", cv2.resize(cv2.resize(stego_img, None, fx=.9, fy=.9, interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)),
    ("تصغير 0.5", cv2.resize(stego_img, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)),
    ("إزاحة بكسل واحد (قص)", cv2.copyMakeBorder(stego_img[1:, 1:], 0, 1, 0, 1, cv2.BORDER_REPLICATE)),
    ("JPEG جودة 90", cv2.imdecode(cv2.imencode(".jpg", stego_img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)),
    ("ضوضاء غاوسية σ=1", np.clip(f + np.random.default_rng(0).normal(0, 1, f.shape), 0, 255).astype(np.uint8)),
]

print(f"{'الهجوم':<28} | {'دقة البتات':>10} | {'استخراج مباشر':>13} | {'مع بحث السطوع':>14}")
for name, att in attacks:
    n, acc, ok, ok_r = run(name, att, orig_bits)
    robust_txt = "—" if ok_r is None else ("نعم" if ok_r else "لا")
    print(f"{n:<28} | {acc:9.1f}% | {'نعم' if ok else 'لا':>13} | {robust_txt:>14}")

"""يقيس مقاومة robust_stego أمام التعديلات، ويعرض جودة الصورة (PSNR) لكل قيمة DELTA."""
import numpy as np, cv2, skimage.data as sd
import robust_stego as R

PW, MSG = "Sana@2026", "نص تجريبي للاختبار " * 4

def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)

cover = cv2.cvtColor(sd.astronaut(), cv2.COLOR_RGB2BGR)

for delta in (12.0, 20.0):
    R.DELTA = delta
    st = R.embed_image(cover, MSG, PW)
    orig = np.unpackbits(np.frombuffer(
        R._encode_payload(MSG, PW, R._plan(cover.shape, PW)["nbits"]), np.uint8))
    print(f"\n=== DELTA = {delta}  |  PSNR = {psnr(cover, st):.1f} dB  |  "
          f"السعة {R.capacity_bytes(cover.shape, PW)} بايت ===")
    f = st.astype(np.float32)
    attacks = [
        ("بدون تعديل", st),
        ("سطوع +1", np.clip(f + 1, 0, 255).astype(np.uint8)),
        ("سطوع +5", np.clip(f + 5, 0, 255).astype(np.uint8)),
        ("سطوع -5", np.clip(f - 5, 0, 255).astype(np.uint8)),
        ("سطوع +20", np.clip(f + 20, 0, 255).astype(np.uint8)),
        ("تباين x1.1", np.clip((f - f.mean()) * 1.1 + f.mean(), 0, 255).astype(np.uint8)),
        ("gamma 1.2", np.round(255 * (f / 255) ** (1 / 1.2)).astype(np.uint8)),
        ("JPEG جودة 90", cv2.imdecode(cv2.imencode(".jpg", st, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)),
        ("JPEG جودة 75", cv2.imdecode(cv2.imencode(".jpg", st, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], cv2.IMREAD_COLOR)),
        ("ضوضاء غاوسية σ=1", np.clip(f + np.random.default_rng(0).normal(0, 1, f.shape), 0, 255).astype(np.uint8)),
        ("ضوضاء غاوسية σ=3", np.clip(f + np.random.default_rng(0).normal(0, 3, f.shape), 0, 255).astype(np.uint8)),
        ("تصغير 0.9 ثم إعادة الحجم", cv2.resize(cv2.resize(st, None, fx=.9, fy=.9, interpolation=cv2.INTER_AREA), (st.shape[1], st.shape[0]), interpolation=cv2.INTER_LINEAR)),
        ("تصغير 0.5", cv2.resize(st, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)),
    ]
    print(f"{'الهجوم':<28} | {'دقة البتات':>10} | {'استخراج ناجح':>12}")
    for name, att in attacks:
        try:
            got = R._decode_bits(att, PW)
            m = min(got.size, orig.size)
            acc = (got[:m] == orig[:m]).mean() * 100
        except Exception:
            acc = float('nan')
        try:
            ok = R.extract_image(att, PW) == MSG
        except (ValueError, Exception):
            ok = False
        print(f"{name:<28} | {acc:9.1f}% | {'نعم' if ok else 'لا':>12}")

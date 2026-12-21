"""
إخفاء رسالة في صورة بالتعلم العميق (Encoder / Decoder) - نسخة تعليمية مصغّرة
مستوحاة من: Baluja (2017) و HiDDeN (Zhu et al., 2018)

الفكرة:
  Encoder(صورة الغلاف, بتات الرسالة)  ->  صورة مُخفى فيها
  Decoder(صورة مُخفى فيها)            ->  بتات الرسالة

التدريب يوازن بين هدفين:
  1) خطأ البتات (BCE)         : يجب أن يستخرج المستقبل الرسالة كاملة
  2) خطأ الصورة (MSE) × lam    : يجب ألا تتغيّر الصورة بصرياً
ومحاكاة القناة (8 بت + ضوضاء) تجعل النموذج يتعلّم مقاومة الضوضاء والتقريب.
"""
import os, sys, math, time, hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import skimage.data as sd
import cv2

torch.set_num_threads(4)
PATCH, MSG_BITS = 64, 256                    # كل كتلة 64×64 تحمل 256 بت
TRAIN_NAMES = ['astronaut', 'camera', 'chelsea', 'coffee', 'coins', 'moon']
TEST_NAME = 'rocket'                         # صورة لم تُستخدم في التدريب
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'dl_stego_model.pt')


# ---------- البيانات ----------
def load_rgb(name):
    im = getattr(sd, name)()
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, -1)
    return im[..., :3]                       # uint8 بشكل HxWx3

def sample_patches(images, n, rng):
    out = np.empty((n, PATCH, PATCH, 3), np.uint8)
    for i in range(n):
        im = images[rng.integers(len(images))]
        y = rng.integers(im.shape[0] - PATCH + 1)
        x = rng.integers(im.shape[1] - PATCH + 1)
        p = im[y:y + PATCH, x:x + PATCH]
        if rng.random() < 0.5:
            p = p[:, ::-1]
        out[i] = np.rot90(p, rng.integers(4))
    return torch.from_numpy(out).permute(0, 3, 1, 2).float() / 255.


# ---------- النموذج ----------
class Encoder(nn.Module):
    def __init__(self, L, ch=32):
        super().__init__()
        self.msg_fc = nn.Linear(L, 4 * 16 * 16)        # الرسالة -> خريطة 16×16 بـ 4 قنوات
        self.img = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU())
        self.body = nn.Sequential(nn.Conv2d(ch + 4, ch, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, cover, bits_pm1):                # bits بقيم -1 / +1
        m = self.msg_fc(bits_pm1).view(-1, 4, 16, 16)
        m = F.interpolate(m, size=cover.shape[-2:], mode='nearest')
        residual = self.body(torch.cat([self.img(cover), m], 1))
        return torch.clamp(cover + residual, 0, 1)     # التعلّم بالفرق عن الغلاف

class Decoder(nn.Module):
    def __init__(self, L, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),   # 32×32
            nn.Conv2d(32, ch, 3, stride=2, padding=1), nn.ReLU(),  # 16×16
            nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(),  # 8×8
            nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU())  # 4×4
        self.fc = nn.Linear(ch * 4 * 4, L)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))         # logits لكل بت

def quantize_ste(x):
    """تقريب إلى 8 بت كما تحفظه ملفات PNG، مع إبقاء التدرّج للتدريب"""
    return x + (torch.round(x * 255) / 255 - x).detach()

def channel(x, sigma):
    """القناة الناقلة: ضوضاء غاوسية ثم تقريب إلى 8 بت"""
    if sigma > 0:
        x = (x + torch.randn_like(x) * sigma).clamp(0, 1)
    return quantize_ste(x)

def psnr(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-12)
    return (10 * torch.log10(1 / mse)).mean().item()


# ---------- التدريب ----------
def train(steps=3000, lam=20.0, sigma_max=4 / 255, batch=32):
    rng = np.random.default_rng(0)
    imgs = [load_rgb(n) for n in TRAIN_NAMES]
    enc, dec = Encoder(MSG_BITS), Decoder(MSG_BITS)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for step in range(1, steps + 1):
        cover = sample_patches(imgs, batch, rng)
        bits = torch.randint(0, 2, (batch, MSG_BITS)).float()
        stego = enc(cover, 2 * bits - 1)
        rec = dec(channel(stego, np.random.uniform(0, sigma_max)))
        l_msg = F.binary_cross_entropy_with_logits(rec, bits)
        l_img = F.mse_loss(stego, cover)
        loss = l_msg + lam * l_img
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == 1:
            acc = ((rec > 0).float() == bits).float().mean().item() * 100
            print(f"step {step:5d} | bce {l_msg.item():.4f} | bit-acc {acc:5.1f}% | "
                  f"img-mse {l_img.item():.2e} | {time.time() - t0:5.0f}s", flush=True)
    torch.save({'enc': enc.state_dict(), 'dec': dec.state_dict()}, MODEL_PATH)
    return enc, dec


# ---------- التقييم ----------
@torch.no_grad()
def eval_dl(enc, dec, test, sigma, seed=1):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2, (len(test), MSG_BITS), generator=g).float()
    stego = enc(test, 2 * bits - 1)
    stego_q = torch.round(stego * 255) / 255
    rec = dec(channel(stego_q, sigma))
    acc = ((rec > 0).float() == bits).float().mean().item()
    return acc, psnr(stego_q, test)

@torch.no_grad()
def eval_lsb(test, sigma, seed=1):
    """خط أساس: استبدال LSB مباشرة في أول 256 قيمة"""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2, (len(test), MSG_BITS), generator=g)
    q = torch.round(test * 255).long().flatten(1)
    st = q.clone()
    st[:, :MSG_BITS] = (q[:, :MSG_BITS] & ~1) | bits
    stego = st.float().view_as(test) / 255
    rq = torch.round(channel(stego, sigma) * 255).long().flatten(1)
    acc = ((rq[:, :MSG_BITS] & 1) == bits).float().mean().item()
    return acc, psnr(stego, test)

def evaluate(enc, dec):
    enc.eval(); dec.eval()
    rng = np.random.default_rng(42)
    test = sample_patches([load_rgb(TEST_NAME)], 256, rng)
    print("\nالتقييم على صورة غير مستخدمة في التدريب (rocket):")
    print(f"{'الضوضاء σ':>12} | {'DL bit-acc':>10} | {'DL PSNR':>8} | {'LSB bit-acc':>11} | {'LSB PSNR':>8}")
    for s255 in (0, 2, 4):
        sigma = s255 / 255
        a1, p1 = eval_dl(enc, dec, test, sigma)
        a2, p2 = eval_lsb(test, sigma)
        print(f"{s255:>9}/255 | {a1*100:9.1f}% | {p1:7.1f} | {a2*100:10.1f}% | {p2:7.1f}")
    enc.train(); dec.train()


# ---------- عرض رسالة نصية داخل صورة 256×256 ----------
TILE = 64
CAP_BYTES = (256 // TILE) ** 2 * MSG_BITS // 8        # 16 كتلة × 256 بت = 512 بايت

def seed_from(pw):
    return int.from_bytes(hashlib.sha256(pw.encode('utf-8')).digest()[:8], 'big')

def tiles(img):                                       # 3×256×256 -> 16 × 3×64×64
    t = img.unfold(1, TILE, TILE).unfold(2, TILE, TILE)
    return t.permute(1, 2, 0, 3, 4).reshape(-1, 3, TILE, TILE)

def untile(t):                                        # 16 × 3×64×64 -> 3×256×256
    return t.reshape(4, 4, 3, TILE, TILE).permute(2, 0, 3, 1, 4).reshape(3, 256, 256)

def load_models():
    ck = torch.load(MODEL_PATH, weights_only=True)
    enc, dec = Encoder(MSG_BITS), Decoder(MSG_BITS)
    enc.load_state_dict(ck['enc']); dec.load_state_dict(ck['dec'])
    return enc.eval(), dec.eval()

def demo(text, pw, out_dir=HERE):
    enc, dec = load_models()
    im = load_rgb(TEST_NAME)[0:256, 100:356]          # قطعة 256×256 من صورة الاختبار
    cover = torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 255.

    # 1) تجهيز الإطار: طول (2 بايت) + النص + حشو صفري، ثم تشفيره بمفتاح من كلمة السر
    data = text.encode('utf-8')
    if len(data) > CAP_BYTES - 2:
        raise SystemExit(f"النص أطول من السعة ({CAP_BYTES - 2} بايت)")
    frame = len(data).to_bytes(2, 'big') + data
    frame += bytes(CAP_BYTES - len(frame))
    key = np.random.default_rng(seed_from(pw)).integers(0, 256, CAP_BYTES, dtype=np.uint8)
    payload = np.frombuffer(frame, np.uint8) ^ key
    bits = np.unpackbits(payload).astype(np.float32).reshape(-1, MSG_BITS)

    # 2) الإخفاء: كل كتلة 64×64 تستقبل 256 بت
    with torch.no_grad():
        stego = untile(enc(tiles(cover), 2 * torch.from_numpy(bits) - 1))
    stego_u8 = np.round(stego.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    png = f'{out_dir}/dl_stego_demo.png'
    cv2.imwrite(png, stego_u8[:, :, ::-1])            # OpenCV يكتب BGR

    # 3) الاستخراج من ملف PNG المحفوظ
    rd = torch.from_numpy(cv2.imread(png)[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.
    with torch.no_grad():
        rec = dec(tiles(rd))
    got = np.packbits((rec > 0).numpy().astype(np.uint8).reshape(-1)) ^ key
    frame_out = got.tobytes()
    n = int.from_bytes(frame_out[:2], 'big')
    try:
        recovered = frame_out[2:2 + n].decode('utf-8') if n <= CAP_BYTES - 2 else None
    except UnicodeDecodeError:
        recovered = None
    bit_acc = ((rec > 0).numpy().astype(np.uint8).reshape(-1) == np.unpackbits(payload)).mean()

    # 4) مقارنة بصرية: الغلاف | المُخفى فيه | الفرق مُكبّراً 20 مرة
    diff = np.clip(np.abs(stego_u8.astype(int) - im.astype(int)) * 20, 0, 255).astype(np.uint8)
    panel = np.hstack([im, stego_u8, diff])[:, :, ::-1]
    cv2.imwrite(f'{out_dir}/dl_stego_visual.png', panel)

    print(f"الصورة المُخفى فيها: {png}")
    print(f"دقة استخراج البتات: {bit_acc * 100:.2f}%")
    print(f"PSNR: {psnr(torch.from_numpy(stego_u8).permute(2,0,1).float()/255, cover):.2f} dB")
    print(f"الرسالة المستخرجة بكلمة السر الصحيحة: {recovered!r}")
    wrong = np.packbits((rec > 0).numpy().astype(np.uint8).reshape(-1)) ^ \
        (np.random.default_rng(seed_from(pw + 'x')).integers(0, 256, CAP_BYTES, dtype=np.uint8))
    print(f"بكلمة سر خاطئة: بايتات غير منطقية (أول 2 بايت = {int.from_bytes(wrong.tobytes()[:2],'big')})")


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'train'
    if cmd == 'train':
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
        lam = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
        enc, dec = train(steps, lam)
        evaluate(enc, dec)
    elif cmd == 'demo':
        demo(sys.argv[2], sys.argv[3])

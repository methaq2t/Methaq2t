#!/usr/bin/env python3
"""
robust_stego.py - إخفاء نص مقاوم لتغيّر السطوع وضغط JPEG والضوضاء الخفيفة

الفكرة:
  - الإخفاء في معاملات DCT لقناة الإضاءة Y داخل كتل 8×8، وليس في البتات الصغرى.
  - تغيير السطوع الموحّد يغيّر معامل DC فقط، فمعاملات AC تبقى كما هي.
  - QIM: كل بت يُخزَّن بجعل المعامل قريباً من شبكة زوجية أو فردية بخطوة DELTA.
  - كل بت يُكرَّر REPEAT مرات في أماكن مختلفة، ويُحسم بتصويت الأغلبية.
  - المواقع والترتيب يعتمدان على كلمة السر.

حدود الطريقة:
  - تغيير حجم الصورة أو قصّها يغيّر شبكة الكتل، فلا تُستخرج الرسالة.
  - السعة أقل بكثير من طريقة البتات الصغرى، وهذا ثمن المتانة.

الاستخدام:
  python robust_stego.py embed   صورة.png ناتج.png --password كلمة --text "رسالة"
  python robust_stego.py extract ناتج.png --password كلمة
"""
import argparse
import getpass
import hashlib
import random
import sys

import hashlib

import cv2
import numpy as np
import reedsolo

import stego  # نعيد استخدام المفتاح وتوليد مفتاح التشفير من stego.py

DELTA = 20.0   # خطوة QIM: أكبر = متانة أعلى وتشويه أكبر
REPEAT = 5     # تكرار كل بت (عدد فردي لتصويت واضح)
M = 4          # عدد المعاملات المستخدمة في كل كتلة
BLOCK = 8
NSYM = 64      # بايتات التصحيح لكل كلمة رمزية: تصحّح حتى 32 بايتاً تالفاً
CW = 255       # طول الكلمة الرمزية
KDATA = CW - NSYM

# معاملات متوسطة التردد (u+v بين 2 و6): لا DC ولا الترددات العالية الهشّة
CANDS = [(u, v) for u in range(BLOCK) for v in range(BLOCK) if 2 <= u + v <= 6]
CU = np.array([c[0] for c in CANDS])
CV = np.array([c[1] for c in CANDS])


def _dct_matrix():
    D = np.zeros((BLOCK, BLOCK))
    for k in range(BLOCK):
        c = np.sqrt(1 / BLOCK) if k == 0 else np.sqrt(2 / BLOCK)
        for n in range(BLOCK):
            D[k, n] = c * np.cos(np.pi * (2 * n + 1) * k / (2 * BLOCK))
    return D

D = _dct_matrix()          # مصفوفة DCT متعامدة: العكس = الترانسبوز


def _to_blocks(Y):
    H, W = Y.shape
    return Y.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)

def _from_blocks(B, H, W):
    return B.reshape(H // 8, W // 8, 8, 8).transpose(0, 2, 1, 3).reshape(H, W)

def _forward(B):           # C = D · B · Dᵀ
    return np.einsum("ki,nij,lj->nkl", D, B, D)

def _inverse(C):           # B = Dᵀ · C · D
    return np.einsum("ki,nkl,lj->nij", D, C, D)


def _plan(shape, pw):
    """كل ما يحتاجه الطرفان: أبعاد الشبكة، مواقع المعاملات، وخريطة البتات والشرائح"""
    H8, W8 = shape[0] // 8 * 8, shape[1] // 8 * 8
    N = (H8 // 8) * (W8 // 8)
    seed = stego._seed(pw)
    pos = np.array([random.Random(stego._key_int(seed, "pos", b)).sample(range(len(CANDS)), M)
                    for b in range(N)], dtype=np.int64).reshape(N, M)
    us, vs = CU[pos], CV[pos]                       # (N, M)
    order = list(range(N * M))
    random.Random(stego._key_int(seed, "slots")).shuffle(order)
    nbits = (N * M) // REPEAT
    slot_for_bit = np.array(order[: nbits * REPEAT], dtype=np.int64).reshape(nbits, REPEAT)
    return {"H8": H8, "W8": W8, "N": N, "us": us, "vs": vs,
            "slot_for_bit": slot_for_bit, "nbits": nbits}


def _qim_embed(c, bit):
    off = bit * DELTA / 2
    return np.round((c - off) / DELTA) * DELTA + off

def _qim_decode(c):
    d0 = np.abs(c - np.round(c / DELTA) * DELTA)
    off = DELTA / 2
    d1 = np.abs(c - (np.round((c - off) / DELTA) * DELTA + off))
    return (d1 < d0).astype(np.int64)


def _ncw(nbits):
    """عدد الكلمات الرمزية الكاملة التي تتسع لها الشرائح"""
    return (nbits // 8) // CW

def capacity_bytes(shape, pw):
    p = _plan(shape, pw)
    return max(0, _ncw(p["nbits"]) * KDATA - stego.HEADER)

def _encode_payload(message, pw, nbits):
    """طول + تحقق + نص، مشفّر بمفتاح كلمة السر، ثم مُصحَّح بـ Reed-Solomon"""
    ncw = _ncw(nbits)
    kdata = ncw * KDATA
    data = message.encode("utf-8")
    if len(data) + stego.HEADER > kdata:
        raise ValueError(f"الرسالة كبيرة: السعة {max(0, kdata - stego.HEADER)} بايت")
    plain = len(data).to_bytes(4, "big") + hashlib.sha256(data).digest()[:4] + data
    plain += bytes(kdata - len(plain))
    ks = stego._keystream(pw, kdata)
    scrambled = (np.frombuffer(plain, np.uint8) ^ np.frombuffer(ks, np.uint8)).tobytes()
    rs = reedsolo.RSCodec(NSYM)
    return b"".join(bytes(rs.encode(scrambled[i * KDATA:(i + 1) * KDATA])) for i in range(ncw))

def _decode_payload(bits, pw, nbits):
    ncw = _ncw(nbits)
    kdata = ncw * KDATA
    raw = np.packbits(bits[: ncw * CW * 8]).tobytes()
    rs = reedsolo.RSCodec(NSYM)
    out = bytearray()
    try:
        for i in range(ncw):
            out += bytes(rs.decode(raw[i * CW:(i + 1) * CW])[0])
    except reedsolo.ReedSolomonError:
        raise ValueError("تعذّر تصحيح البيانات: الصورة تالفة أكثر من قدرة التصحيح، "
                         "أو كلمة السر خاطئة، أو لا توجد رسالة مخفية")
    ks = stego._keystream(pw, kdata)
    plain = (np.frombuffer(bytes(out), np.uint8) ^ np.frombuffer(ks, np.uint8)).tobytes()
    if len(plain) < stego.HEADER:
        raise ValueError("لا توجد رسالة مخفية في هذه الصورة")
    length = int.from_bytes(plain[:4], "big")
    if length > len(plain) - stego.HEADER:
        raise ValueError("كلمة السر خاطئة أو لا توجد رسالة مخفية")
    data = plain[stego.HEADER:stego.HEADER + length]
    if hashlib.sha256(data).digest()[:4] != plain[4:8]:
        raise ValueError("كلمة السر خاطئة أو لا توجد رسالة مخفية")
    return data.decode("utf-8")


def embed_image(img, message, pw):
    p = _plan(img.shape, pw)
    codeword = _encode_payload(message, pw, p["nbits"])
    bits = np.unpackbits(np.frombuffer(codeword, np.uint8)).astype(np.int64)

    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Y = ycc[:, :, 0].astype(np.float64)
    H8, W8, N = p["H8"], p["W8"], p["N"]
    C = _forward(_to_blocks(Y[:H8, :W8]))
    rows = np.arange(N)[:, None]
    vals = C[rows, p["us"], p["vs"]].ravel()        # قيمة كل شريحة (N·M)

    target = np.full(N * M, -1, dtype=np.int64)
    target[p["slot_for_bit"][: bits.size].ravel()] = np.repeat(bits, REPEAT)
    sel = target >= 0
    vals[sel] = _qim_embed(vals[sel], target[sel])

    C[rows, p["us"], p["vs"]] = vals.reshape(N, M)
    Y2 = Y.copy()
    Y2[:H8, :W8] = _from_blocks(_inverse(C), H8, W8)
    ycc[:, :, 0] = np.clip(np.round(Y2), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def _decode_bits(img, pw):
    """البتات بعد تصويت الأغلبية، قبل فك التشفير (تُستخدم أيضاً للقياس)"""
    p = _plan(img.shape, pw)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Y = ycc[:, :, 0].astype(np.float64)
    C = _forward(_to_blocks(Y[:p["H8"], :p["W8"]]))
    rows = np.arange(p["N"])[:, None]
    hard = _qim_decode(C[rows, p["us"], p["vs"]].ravel())
    votes = hard[p["slot_for_bit"]].sum(axis=1)
    return (votes * 2 > REPEAT).astype(np.uint8)

def extract_image(img, pw):
    p = _plan(img.shape, pw)
    return _decode_payload(_decode_bits(img, pw), pw, p["nbits"])


def _read(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"تعذّر قراءة الصورة: {path}")
    return img

def embed(src, dst, message, pw):
    if not dst.lower().endswith((".png", ".bmp")):
        raise ValueError("احفظ الناتج بصيغة PNG أو BMP")
    out = embed_image(_read(src), message, pw)
    if not cv2.imwrite(dst, out):
        raise IOError(f"تعذّر حفظ الملف: {dst}")
    return out

def extract(src, pw):
    return extract_image(_read(src), pw)


def main(argv=None):
    ap = argparse.ArgumentParser(description="إخفاء نص مقاوم للسطوع وJPEG")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("src"); e.add_argument("dst")
    e.add_argument("--text"); e.add_argument("--file"); e.add_argument("--password")
    x = sub.add_parser("extract")
    x.add_argument("src"); x.add_argument("--password")
    args = ap.parse_args(argv)
    try:
        pw = args.password or getpass.getpass("كلمة السر: ")
        if args.cmd == "embed":
            msg = open(args.file, encoding="utf-8").read() if args.file else (
                args.text if args.text is not None else sys.stdin.read().rstrip("\n"))
            embed(args.src, args.dst, msg, pw)
            print(f"تم الإخفاء في: {args.dst}")
        else:
            print(extract(args.src, pw))
    except (ValueError, IOError, FileNotFoundError) as err:
        print(f"خطأ: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

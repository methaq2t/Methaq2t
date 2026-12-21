# EBH-LSB — Hiding a secret, encrypted message in an image with a block-based method

Paper: `Hiding_Secret_Encrypted_Message_EBH-LSB.docx` (Word).

| File | Purpose |
|---|---|
| `ebh_lsb.py` | The method: PBKDF2 keys, AES-256-GCM, complexity-ranked 8 x 8 blocks, Hamming-coded LSB |
| `experiments3.py` | Every number, table and figure of the paper (results in `results/`, figure in `figures/`) |
| `fix_docx3.py` | Post-processing of the Word export (author block, captions, sub/superscripts) |

Requirements: Python 3.10+, `numpy`, `opencv-python`, `scipy`, `matplotlib`, `cryptography`.
The images and steganalysis helpers come from `../block_stego/RB-LSB_package`.

```
python3 experiments3.py                 # all experiments (about 6 minutes on 4 cores)
python3 experiments3.py quality bound   # selected experiments only
```

Example:

```python
import cv2, ebh_lsb as E
cover = cv2.imread("../block_stego/RB-LSB_package/data/images_sipi/peppers.png")
stego, info = E.embed(cover, "رسالة سرية", "my password")
cv2.imwrite("stego.png", stego)                 # PNG only: JPEG destroys the message
print(E.extract(cv2.imread("stego.png"), "my password"))
```

A wrong password, a clean image or a damaged stego image raises `ValueError` (the GCM tag fails).

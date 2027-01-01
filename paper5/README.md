# Paper 5 — Dynamic quadtree partitioning and message compression for small cover images (DQ-LSB)

Paper: `Dynamic_Partitioning_Compression_Small_Covers.docx` (Word). References: only the 16 supplied sources.

| File | Purpose |
|---|---|
| `dq_lsb.py` | The method: dynamic quadtree partition (split while a block is busier than half the image mean), ranking from bits 3–7, message-driven depth map (busiest samples take the extra bit), packing with `msg_codec`, encrypted header + CRC-32 |
| `experiments5.py` | Every number of the paper: SEQ / RB (8×8) / RB4 (4×4) / DQ / RB+C / DQ+C on 64, 128 and 256-pixel covers, Arabic and English messages of 128–8,192 characters; split factor test; PSNR against payload; smallest cover; comparison with the sources; time; reliability (`results/*.json`) |
| `figures/fig2_partition_house.png` | Figure 2: partition of House and the samples changed by fixed 8×8 blocks and by DQ-LSB |

Uses `../block_stego/RB-LSB_package` (`msg_codec.py`, `rb_stego.py`, the USC-SIPI covers) and the texts in `../paper4/texts`.

```
python3 experiments5.py        # about 75 seconds; needs numpy, opencv-python, scikit-image
```

```python
import cv2, dq_lsb
img = cv2.imread("cover.png")
stego, info = dq_lsb.embed(img, "رسالة سرية", "key")
cv2.imwrite("stego.png", stego)
print(dq_lsb.extract(cv2.imread("stego.png"), "key"))
```

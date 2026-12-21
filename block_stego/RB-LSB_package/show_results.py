"""
Show the results of run_experiments.py as readable tables (the same tables as the paper).

    py -3.14 show_results.py                  (USC-SIPI images of the paper)
    py -3.14 show_results.py --dataset extra  (earlier 8-image set)

Prints the tables and also writes:
    results/summary.txt          all tables as text (open with Notepad)
    results/table_*.csv          one file per table (open with Excel)
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
RES = os.path.join(HERE, "results_extra" if "extra" in sys.argv[1:] else "results")
OUT = []


def load(name):
    p = os.path.join(RES, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def table(title, header, rows, csv_name):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = "  ".join("-" * n for n in w)
    txt = [title, line, "  ".join(str(h).ljust(n) for h, n in zip(header, w)), line]
    txt += ["  ".join(str(c).ljust(n) for c, n in zip(r, w)) for r in rows]
    txt.append("")
    print("\n".join(txt))
    OUT.extend(txt)
    with open(os.path.join(RES, csv_name), "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header] + rows)


def missing(name):
    msg = f"[{name}.json not found yet - wait until run_experiments.py has finished]\n"
    print(msg)
    OUT.append(msg)


# Table 2: images and capacity
d, c = load("dataset"), load("capacity")
if d and c:
    cap = {r["image"]: r for r in c}
    rows = [[r["image"], f'{r["H"]} x {r["W"]}', f'{2 * r["mean_complexity"]:.1f}'] +
            [f'{cap[r["image"]][f"k{k}_bytes"] / 1024:.1f}' for k in range(1, 5)] for r in d["images"]]
    table("Table 2. Test images and capacity (KB) at b = 8",
          ["Image", "Size", "Mean complexity", "k=1", "k=2", "k=3", "k=4"], rows, "table2_capacity.csv")
else:
    missing("dataset/capacity")

# Table 3 and Figure 3: quality against payload
q = load("quality")
if q:
    order = [("B1024", "1 KB"), ("B2048", "2 KB"), ("B3072", "3 KB"), ("B8192", "8 KB"),
             ("R0.05", "0.05 bps"), ("R0.1", "0.10 bps"), ("R0.25", "0.25 bps"), ("R0.5", "0.50 bps"),
             ("R1.0", "1.0 bps"), ("R1.5", "1.5 bps"), ("R2.0", "2.0 bps"), ("R3.0", "3.0 bps"), ("R3.9", "3.9 bps")]
    meths = ["seq", "scatter", "block-raster", "block-random", "rank"]
    rows = []
    for key, lab in order:
        v = q[key]
        rows.append([lab, v["rank"]["k"][0], f'{v["rank"]["psnr"]:.2f}', f'{v["rank-k4"]["psnr"]:.2f}'] +
                    [f'{(1 - v[m]["ssim"]) * 1e4:.2f}' for m in meths] +
                    [f'{v["rank"]["smooth_mse"]:.4f}', "yes" if all(v[m]["all_ok"] for m in v) else "NO"])
    table("Table 3 / Figure 3. Quality against payload (mean over the images). 1-SSIM in units of 1e-4",
          ["Payload", "k", "PSNR RB-LSB", "PSNR 4-bit", "SEQ", "SCATTER", "BLOCK-RASTER", "BLOCK-RANDOM",
           "RB-LSB", "Smooth MSE RB-LSB", "All extracted"], rows, "table3_quality.csv")
else:
    missing("quality")

# Table 4: block size
b = load("blocksize")
if b:
    rows = [[lab] + [f'{(1 - d[s]["ssim"]) * 1e4:.2f}' for s in ("4", "8", "16")] +
            [f'{d[s]["smooth_mse"]:.5f}' for s in ("4", "8", "16")] for lab, d in b.items()]
    table("Table 4. Block size (1-SSIM in units of 1e-4, smooth-region MSE)",
          ["Payload", "b=4", "b=8", "b=16", "smooth b=4", "smooth b=8", "smooth b=16"], rows, "table4_blocksize.csv")
else:
    missing("blocksize")

# Table 5: comparison with the YUV block method
s = load("sources_comparison")
if s:
    rows = [[r["image"], f'{r["kb"]} KB', f'{r["psnr"]:.2f}', f'{r["psnr_k4"]:.2f}', f'{r["yuv_roundtrip_psnr"]:.2f}']
            for r in s]
    table("Table 5. PSNR (dB) for the images and message sizes of the YUV block method [5]",
          ["Image", "Message", "RB-LSB", "RB-LSB-4", "YUV round trip only"], rows, "table5_yuv.csv")
else:
    missing("sources_comparison")

# Table 6: comparison with DuoHide
h = load("duohide_comparison")
if h:
    rows = [[f'{r["kb"]} KB', r["image"], f'{100 * r["ratio"]:.1f} %',
             f'{r["psnr"]:.2f}' if r["fits"] else "does not fit", r.get("k", "-")] for r in h]
    table("Table 6. RB-LSB PSNR (dB) for the secret sizes of DuoHide [7]",
          ["Secret", "Image", "Share of cover", "PSNR", "k"], rows, "table6_duohide.csv")
else:
    missing("duohide_comparison")

# Figure 6: steganalysis
g = load("steganalysis")
if g:
    rates = sorted({float(k.split("|")[1]) for k in g["by"]})
    rows = []
    for det in ("WS", "RS", "SPA"):
        for m in ("seq", "scatter", "block-random", "rank"):
            rows.append([det, m] + [f'{g["by"][f"{m}|{a:g}"][f"auc_{det}"]:.3f}' for a in rates])
    table("Figure 6. Detection AUC (0.5 = chance) against payload in bits per sample",
          ["Detector", "Method"] + [f"{a:g}" for a in rates], rows, "figure6_steganalysis.csv")
else:
    missing("steganalysis")

# Section 5.7: integrity and run time
i, t = load("integrity"), load("runtime")
if i:
    rows = [["Exact round trips", f'{i["exact"]} / {i["round_trips"]}'],
            ["Wrong keys accepted", f'{i["wrong_keys_accepted"]} / {i["wrong_keys_tested"]}'],
            ["Clean covers accepted", f'{i["clean_covers_accepted"]} / {i["clean_covers_tested"]}'],
            ["Other block sizes found", i["other_block_sizes_found"]]]
    table("Section 5.7. Integrity", ["Test", "Result"], rows, "integrity.csv")
if t:
    rows = [[r["payload"], r["bytes"], r["k"], f'{r["embed_ms"]:.1f}', f'{r["extract_ms"]:.1f}'] for r in t]
    table("Section 5.7. Run time on Peppers (ms, your computer)",
          ["Payload", "Bytes", "k", "Embed", "Extract"], rows, "runtime.csv")

# Robust layer (robust_eval.py)
rb = load("robust_eval")
if rb:
    tags = list(rb["runs"])
    first = rb["runs"][tags[0]]["attacks"]
    rows = []
    for name in first:
        rows.append([name] + [f'{rb["runs"][t]["attacks"][name]["robust"]}/{rb["runs"][t]["attacks"][name]["n"]}' for t in tags]
                    + [f'{first[name]["lsb"]}/{first[name]["n"]}'])
    rows.append(["PSNR (dB)"] + [f'{rb["runs"][t]["mean_psnr"]:.2f}' for t in tags] + ["-"])
    rows.append(["SSIM"] + [f'{rb["runs"][t]["mean_ssim"]:.4f}' for t in tags] + ["-"])
    hdr = ["Attack"] + [f'{rb["runs"][t]["chars"]} chars, strength {rb["runs"][t]["strength"]}' for t in tags] + ["LSB"]
    table("Robust layer: images whose message was recovered exactly after each attack", hdr, rows, "robust.csv")

if OUT:
    with open(os.path.join(RES, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print(f"Saved: {os.path.join(RES, 'summary.txt')} and the table_*.csv files (open them with Excel).")

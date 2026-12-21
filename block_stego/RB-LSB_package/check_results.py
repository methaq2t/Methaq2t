"""
Compare results/ (your run) with reference_results/ (the run reported in the paper).
Run after run_experiments.py:   py -3 check_results.py   (add --dataset extra for the earlier 8-image set)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUF = "_extra" if "extra" in sys.argv[1:] else ""
REF, RES = os.path.join(HERE, "reference_results" + SUF), os.path.join(HERE, "results" + SUF)


def diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))) or \
                not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9):
            out.append(f"{path}: {a} != {b}")
    elif a != b:
        out.append(f"{path}: {a} != {b}")


bad = 0
for f in sorted(os.listdir(REF)):
    p = os.path.join(RES, f)
    if not os.path.exists(p):
        print(f"{f:28s} MISSING (run run_experiments.py first)"); bad += 1; continue
    with open(os.path.join(REF, f), encoding="utf-8") as fa, open(p, encoding="utf-8") as fb:
        out = []
        diff(json.load(fa), json.load(fb), "", out)
    print(f"{f:28s} {'OK' if not out else 'DIFFERENT (' + str(len(out)) + ')'}")
    for line in out[:5]:
        print("    ", line)
    bad += bool(out)
print(("\nALL RESULTS MATCH THE PAPER" if not SUF else "\nALL RESULTS MATCH THE EXTRA-SET REFERENCE") if not bad else f"\n{bad} file(s) differ from the reference")
sys.exit(1 if bad else 0)

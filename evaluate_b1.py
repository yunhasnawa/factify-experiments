"""Abstention-aware evaluation, same protocol as FACTIFY (positive class = Hoax).
Reports coverage, accuracy/precision/recall/F1 on answered items, and
overall accuracy (correct answers / 100 = acc_answered x coverage)."""
import csv, glob, os
ROOT = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(os.getenv("B1_OUTDIR", os.path.join(ROOT, "output")), "b1_*.csv"))):
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    gt = lambda r: "Valid" if r["ground_truth"] == "Benar" else "Hoax"
    ans = [r for r in rows if r["prediction"] in ("Valid", "Hoax")]
    tp = sum(gt(r) == "Hoax" and r["prediction"] == "Hoax" for r in ans)
    fp = sum(gt(r) == "Valid" and r["prediction"] == "Hoax" for r in ans)
    tn = sum(gt(r) == "Valid" and r["prediction"] == "Valid" for r in ans)
    fn = sum(gt(r) == "Hoax" and r["prediction"] == "Valid" for r in ans)
    n = len(ans); acc = (tp + tn) / n if n else 0
    p = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0
    lat = sorted(float(r["latency"]) for r in rows)
    print(f"{os.path.basename(f)}: N={len(rows)} answered={n} abstain={len(rows)-n} "
          f"TP={tp} FP={fp} TN={tn} FN={fn} acc={acc*100:.2f} P={p*100:.2f} R={rc*100:.2f} F1={f1*100:.2f} "
          f"overall_acc={(tp+tn)/len(rows)*100:.1f} lat_mean={sum(lat)/len(lat):.2f}s")

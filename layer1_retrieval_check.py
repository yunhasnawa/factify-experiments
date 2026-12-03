"""Layer-1 retrieval diagnostic (no LLM needed).

For each test item that originally came from TurnBackHoax (TBH), re-run the
TBH search exactly as main.py does (method "title", then "content", limit 20,
first non-empty result wins), using the search keyword each model actually
generated (saved in the hasil/ CSVs). Records:
  - number of candidates and the method that returned them
  - whether the source TBH article (same id) is among the candidates
  - candidate label counts (Benar/Salah/other)
  - API errors (main.py silently skips them)
Output: output/layer1_retrieval.csv
"""
import csv, os, sys, time, json
import requests
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.abspath(__file__))
# local clone of https://github.com/Silfinazarina/factify_hoax_detector (test set and pipeline results)
REPO = os.getenv("FACTIFY_REPO", os.path.join(ROOT, "..", "factify_hoax_detector"))
load_dotenv(os.path.join(ROOT, ".env"))
KEY = os.getenv("TURNBACKHOAX_API_KEY")
URL = "https://yudistira.turnbackhoax.id/api/antihoax/search"
RUNS = {
    "gpt-oss-120b": "hasil/gpt-120b-revised/hasil_pengujian_gpt_revisi.csv",
    "llama-3.1-8b": "hasil/llama8b/hasil_pengujian_llama8b.csv",
    "llama-3.2-3b": "hasil/llama3b-revised/hasil_pengujian_revisi.csv",
}
OUT = os.path.join(ROOT, "output", "layer1_retrieval.csv")


def search(keyword):
    errors = []
    for method in ["title", "content"]:
        try:
            r = requests.post(URL, data={"key": KEY, "method": method, "value": keyword, "limit": 20}, timeout=10)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            errors.append(f"{method}:{type(e).__name__}")
            continue
        if data:
            return method, data, errors
    return "", [], errors


def main():
    tbh_ids = set()
    for f in ["dataset_benar_TBH.csv", "dataset_salah_TBH.csv"]:
        with open(os.path.join(REPO, "dataset/csv", f), encoding="utf-8-sig") as fh:
            tbh_ids |= {r["id"].strip() for r in csv.DictReader(fh)}
    with open(os.path.join(REPO, "dataset/csv/dataset_pengujian_revisi.csv"), encoding="utf-8-sig") as fh:
        test = {r["id"].strip(): r for r in csv.DictReader(fh)}
    items = [i for i in test if i in tbh_ids]
    print("TBH-derived test items:", len(items), file=sys.stderr)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    for model, path in RUNS.items():
        with open(os.path.join(REPO, path), encoding="utf-8-sig") as fh:
            res = {r["id"].strip(): r for r in csv.DictReader(fh)}
        for i in items:
            r = res.get(i, {})
            kw = (r.get("search_keyword") or "").strip()
            method, data, errors = search(kw) if kw else ("", [], ["no_keyword"])
            ids = [str(d.get("id", "")).strip() for d in data]
            labels = [str(d.get("status", "")).strip().lower() for d in data]
            rows.append({
                "model": model, "id": i, "ground_truth": test[i]["status_groundtruth"],
                "prediction": r.get("prediction", ""), "layer": r.get("layer", ""),
                "search_keyword": kw, "method": method, "n_candidates": len(data),
                "source_found": i in ids, "source_rank": (ids.index(i) + 1) if i in ids else "",
                "n_benar": labels.count("benar"), "n_salah": labels.count("salah"),
                "n_other": len(labels) - labels.count("benar") - labels.count("salah"),
                "errors": ";".join(errors),
            })
            time.sleep(0.3)
        print(model, "done", file=sys.stderr)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("written", OUT, file=sys.stderr)


if __name__ == "__main__":
    main()

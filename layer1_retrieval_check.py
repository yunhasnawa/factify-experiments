"""Layer-1 retrieval diagnostic (no LLM needed).

For each test item that originally came from TurnBackHoax (TBH), re-run the
TBH search exactly as main.py does (method "title", then "content", limit 20,
first non-empty result wins), using the search keyword each model actually
generated (saved in pipeline_results/). Records:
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
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "pipeline_results")
load_dotenv(os.path.join(ROOT, ".env"))
KEY = os.getenv("TURNBACKHOAX_API_KEY")
URL = "https://yudistira.turnbackhoax.id/api/antihoax/search"
RUNS = {
    "gpt-oss-120b": "gpt-oss-120b.csv",
    "llama-3.1-8b": "llama-3.1-8b.csv",
    "llama-3.2-3b": "llama-3.2-3b.csv",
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
    with open(os.path.join(DATA, "turnbackhoax_item_ids.csv"), encoding="utf-8-sig") as fh:
        tbh_ids = {r["id"].strip() for r in csv.DictReader(fh)}
    with open(os.path.join(DATA, "test_set.csv"), encoding="utf-8-sig") as fh:
        test = {r["id"].strip(): r for r in csv.DictReader(fh)}
    items = [i for i in test if i in tbh_ids]
    print("TBH-derived test items:", len(items), file=sys.stderr)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    for model, path in RUNS.items():
        with open(os.path.join(RESULTS, path), encoding="utf-8-sig") as fh:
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

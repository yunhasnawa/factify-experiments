"""Baseline B1: closed-book LLM hoax classification (no evidence retrieval).

The same model judges the preprocessed news text using only its parametric
knowledge. Same decoding settings as FACTIFY (temperature 0; top_p 0.1 on Groq).
The model may abstain ("tidak diketahui"), so the abstention-aware protocol
used for FACTIFY applies unchanged.

Usage:
  python baseline_closed_book.py --backend groq   --model openai/gpt-oss-120b  --tag gpt-oss-120b
  python baseline_closed_book.py --backend ollama --model llama3.1:8b          --tag llama-3.1-8b
  python baseline_closed_book.py --backend ollama --model llama3.2:3b          --tag llama-3.2-3b
Output (resumable): output/b1_<tag>.csv
"""
import argparse, csv, os, re, sys, time
import emoji
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.abspath(__file__))
# local clone of https://github.com/Silfinazarina/factify_hoax_detector (test set and pipeline results)
REPO = os.getenv("FACTIFY_REPO", os.path.join(ROOT, "..", "factify_hoax_detector"))
try:  # optional: GROQ_API_KEY may also come from the environment
    load_dotenv(os.path.join(ROOT, ".env"))
except OSError as e:
    print("warning: .env not readable:", type(e).__name__, file=sys.stderr)

PROMPT = """Tugas:
Tentukan apakah berita berikut merupakan berita valid atau hoaks berdasarkan pengetahuan yang kamu miliki.

Aturan:
- Jangan mencari atau mengandaikan sumber tambahan; gunakan hanya pengetahuanmu.
- Jawab "valid" jika isi berita sesuai fakta.
- Jawab "hoaks" jika isi berita tidak sesuai fakta atau menyesatkan.
- Jawab "tidak diketahui" jika pengetahuanmu tidak cukup untuk memutuskan.

Format jawaban:
Baris pertama hanya berisi salah satu dari: valid / hoaks / tidak diketahui
Baris kedua berisi alasan singkat (maksimal 2 kalimat).

Berita:
{berita}
"""


def preprocessing_berita(teks):  # identical to main.py
    t = emoji.replace_emoji(teks, replace="")
    t = re.sub(r'http[s]?://\S+', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def parse_label(text):
    first = ""
    for line in text.strip().splitlines():
        if line.strip():
            first = line.strip().lower(); break
    first = re.sub(r"[^a-z ]", "", first).strip()
    if first.startswith("tidak diketahui") or first.startswith("tidak"):
        return "Tidak Diketahui"
    if first.startswith("hoaks") or first.startswith("hoax"):
        return "Hoax"
    if first.startswith("valid"):
        return "Valid"
    low = text.lower()
    hits = [(low.find(k), v) for k, v in [("tidak diketahui", "Tidak Diketahui"), ("hoaks", "Hoax"), ("hoax", "Hoax"), ("valid", "Valid")] if k in low]
    return min(hits)[1] if hits else "Tidak Diketahui"


def make_asker(backend, model):
    if backend == "groq":
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        def ask(p):
            for attempt in range(8):
                try:
                    r = client.chat.completions.create(model=model, temperature=0, top_p=0.1,
                                                       messages=[{"role": "user", "content": p}])
                    return r.choices[0].message.content or ""
                except Exception as e:
                    if "401" in str(e) or "invalid_api_key" in str(e):
                        raise
                    print("retry", attempt, type(e).__name__, file=sys.stderr); time.sleep(10 * (attempt + 1))
            raise RuntimeError("too many retries")
    else:
        import ollama
        def ask(p):
            r = ollama.chat(model=model, messages=[{"role": "user", "content": p}], options={"temperature": 0})
            return r["message"]["content"]
    return ask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["groq", "ollama"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    out = os.path.join(os.getenv("B1_OUTDIR", os.path.join(ROOT, "output")), f"b1_{a.tag}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as fh:
            done = {r["id"] for r in csv.DictReader(fh)}
    with open(os.getenv("B1_DATASET", os.path.join(REPO, "dataset/csv/dataset_pengujian_revisi.csv")), encoding="utf-8-sig") as fh:
        data = list(csv.DictReader(fh))
    ask = make_asker(a.backend, a.model)
    fields = ["id", "ground_truth", "prediction", "latency", "raw"]
    new = not os.path.exists(out)
    with open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new: w.writeheader()
        for row in data:
            if row["id"].strip() in done: continue
            t0 = time.perf_counter()
            raw = ask(PROMPT.format(berita=preprocessing_berita(row["content"])))
            w.writerow({"id": row["id"].strip(), "ground_truth": row["status_groundtruth"],
                        "prediction": parse_label(raw), "latency": round(time.perf_counter() - t0, 3),
                        "raw": raw.strip().replace("\n", " | ")})
            fh.flush()
    print("done", out, file=sys.stderr)


if __name__ == "__main__":
    main()

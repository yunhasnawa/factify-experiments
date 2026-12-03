# FACTIFY: supplementary experiments

Scripts and results for two supplementary experiments in the paper
*Multi-Source Evidence Retrieval Versus Closed-Book Large Language Models for Indonesian News Hoax Detection*:

1. **Closed-book baseline.** The same language model judges each test item without any retrieved evidence
   (valid / hoaks / tidak diketahui), evaluated with the same abstention-aware protocol as the pipeline.
2. **Layer 1 retrieval diagnostic.** For the 50 test items taken from TurnBackHoax, the TurnBackHoax search is
   repeated with the keyword each model generated, without any language model call.

The two-layer verification pipeline itself, the test set, and the pipeline results are in
<https://github.com/Silfinazarina/factify_hoax_detector>.

## Files

| File | Purpose |
|---|---|
| `baseline_closed_book.py` | Runs the closed-book baseline for one model (Groq API or local Ollama). Resumable. |
| `evaluate_b1.py` | Coverage, accuracy, precision, recall, F1 on answered items, overall accuracy, mean latency. |
| `layer1_retrieval_check.py` | Layer 1 retrieval diagnostic (TurnBackHoax API only). |
| `output/b1_<model>.csv` | Closed-book predictions: `id, ground_truth, prediction, latency, raw`. |
| `output/layer1_retrieval.csv` | Diagnostic per model and item: keyword, candidates, whether the source article was retrieved, label counts. |

## Setup

```bash
git clone https://github.com/Silfinazarina/factify_hoax_detector.git ../factify_hoax_detector
pip install -r requirements.txt
cp .env.example .env   # then fill in the keys
```

The scripts read the test set and the pipeline results from `../factify_hoax_detector`.
Set `FACTIFY_REPO` to use another location.

## Usage

```bash
# closed-book baseline (temperature 0; top_p 0.1 on Groq)
python baseline_closed_book.py --backend groq   --model openai/gpt-oss-120b --tag gpt-oss-120b
python baseline_closed_book.py --backend ollama --model llama3.1:8b         --tag llama-3.1-8b
python baseline_closed_book.py --backend ollama --model llama3.2:3b         --tag llama-3.2-3b
python evaluate_b1.py

# Layer 1 retrieval diagnostic (needs TURNBACKHOAX_API_KEY)
python layer1_retrieval_check.py
```

Llama 3.1-8B (`llama-3.1-8b-instant`) was no longer offered by Groq when the baseline was run, so it ran locally
through Ollama with the default 4-bit quantisation. Language model outputs are not fully deterministic, so a new
run may differ slightly from the files in `output/`.

## Results in `output/`

`python evaluate_b1.py` on the included files:

| Model | Answered | Acc (%) | P (%) | R (%) | F1 (%) | Overall Acc (%) | Mean latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-OSS-120B | 39 | 69.23 | 69.44 | 96.15 | 80.65 | 27.0 | 3.9 |
| Llama 3.1-8B | 100 | 51.00 | 66.67 | 4.00 | 7.55 | 51.0 | 6.9 |
| Llama 3.2-3B | 100 | 57.00 | 56.36 | 62.00 | 59.05 | 57.0 | 3.2 |

Hoax is the positive class. Accuracy, precision, recall and F1 are computed on answered items only;
overall accuracy counts every abstention as an error.

# FACTIFY: Closed-Book Baseline and Layer 1 Retrieval Diagnostic

Supplementary code, test set, and results for the paper

> *Multi-Source Evidence Retrieval Versus Closed-Book Large Language Models for Indonesian News Hoax Detection*
>.

The paper compares a two-layer evidence retrieval pipeline (TurnBackHoax first, Google News second) with a
closed-book language model on 100 Indonesian news items. This repository contains everything needed to
reproduce the two experiments that were added to the paper beyond the pipeline itself:

1. **Closed-book baseline.** The same language model judges each test item with no retrieved evidence. It answers
   `Valid`, `Hoax`, or `Unknown` (abstention), and is evaluated with the same abstention-aware protocol as the pipeline.
2. **Layer 1 retrieval diagnostic.** For the 50 test items taken from TurnBackHoax, the TurnBackHoax search is
   repeated with the keyword each model generated, with no language model call. It shows how keyword
   specificity affects retrieval (Table 2 of the paper).

The pipeline source code itself (`main.py`, the Flask interface, and the original evaluation scripts) is in
<https://github.com/Silfinazarina/factify_hoax_detector>. This repository holds copies of the test set and of the
per-model pipeline results, so it runs on its own.

## Repository layout

```
.
├── baseline_closed_book.py       closed-book baseline for one model (Groq API or local Ollama), resumable
├── evaluate_b1.py                metrics for every output/b1_*.csv
├── layer1_retrieval_check.py     Layer 1 retrieval diagnostic (TurnBackHoax API only)
├── data/
│   ├── test_set.csv              the 100 test items: id, status_groundtruth, title, content, tanggal
│   └── turnbackhoax_item_ids.csv ids of the 50 test items taken from TurnBackHoax
├── pipeline_results/             pipeline output per model: id, title, ground_truth, prediction, layer,
│   ├── gpt-oss-120b.csv          latency, claim, search_keyword, reason
│   ├── llama-3.1-8b.csv
│   └── llama-3.2-3b.csv
├── output/
│   ├── b1_<model>.csv            closed-book predictions: id, ground_truth, prediction, latency, raw
│   └── layer1_retrieval.csv      diagnostic per model and item: keyword, candidates, source article retrieved, labels
├── requirements.txt
└── .env.example
```

## Test set

100 Indonesian news items, 50 labelled valid and 50 hoax. Fifty items come from TurnBackHoax (25 valid, 25 hoax)
and fifty from online news found through Google News (25 valid, 25 hoax). Publication dates range from February 2019
to July 2026. The labels of the TurnBackHoax items follow the repository verdict. The Google News items were
collected, fact-checked, and labelled manually, as described in Section 2.2 of the paper.

The news texts belong to their original publishers (MAFINDO/TurnBackHoax and the online news sites). They are included
here only so that the experiments can be reproduced for research purposes.

## Setup

Python 3 with pip.

```bash
pip install -r requirements.txt
cp .env.example .env     # then fill in the keys you need
```

| Variable | Needed for |
|---|---|
| `GROQ_API_KEY` | `baseline_closed_book.py --backend groq` |
| `TURNBACKHOAX_API_KEY` | `layer1_retrieval_check.py` |

The local models need [Ollama](https://ollama.com) with `llama3.1:8b` and `llama3.2:3b` pulled.
The `.env` file is ignored by git. Never commit API keys.

## Usage

```bash
# 1. Metrics for the closed-book results included in output/ (no API key, no model needed)
python evaluate_b1.py

# 2. Re-run the closed-book baseline (temperature 0; top_p 0.1 on Groq)
python baseline_closed_book.py --backend groq   --model openai/gpt-oss-120b --tag gpt-oss-120b
python baseline_closed_book.py --backend ollama --model llama3.1:8b         --tag llama-3.1-8b
python baseline_closed_book.py --backend ollama --model llama3.2:3b         --tag llama-3.2-3b

# 3. Re-run the Layer 1 retrieval diagnostic (queries the TurnBackHoax API)
python layer1_retrieval_check.py
```

The baseline writes `output/b1_<tag>.csv` and can be resumed if it is interrupted. Language model outputs and the
TurnBackHoax index can change over time, so a new run may differ slightly from the files in `output/`.

Llama 3.1-8B (`llama-3.1-8b-instant`) was no longer offered by Groq when the baseline was run, so it ran locally
through Ollama with the default 4-bit quantisation. Its pipeline run used Groq, so the two runs are not on identical
platforms. The effect of quantisation on accuracy was not measured.

## Results

`python evaluate_b1.py` on the included files reproduces the closed-book rows of Table 1 in the paper. Hoax is the
positive class. Accuracy, precision, recall, and F1-score are computed on answered items only; overall accuracy counts
every abstention as an error.

| Model | Answered | Acc (%) | P (%) | R (%) | F1 (%) | Overall Acc (%) | Mean latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-OSS-120B | 39 | 69.23 | 69.44 | 96.15 | 80.65 | 27.0 | 3.9 |
| Llama 3.1-8B | 100 | 51.00 | 66.67 | 4.00 | 7.55 | 51.0 | 6.9 |
| Llama 3.2-3B | 100 | 57.00 | 56.36 | 62.00 | 59.05 | 57.0 | 3.2 |

## Citation

If you use this repository, please cite the paper (reference to be added after publication).

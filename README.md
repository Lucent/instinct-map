# instinct-map

Programs, recorded logs, figures, and explainer for **Instincts Over One Map** — testing how a thin stack of coordinate-free, zero-label, low-bit circuits watching a converged predictive world map reproduces human emotion, humor, and musical taste across unrelated frozen base models: **[instinct.lucent.tools](https://instinct.lucent.tools/)**

Author: Michael Dayah.

## What is in this repository

- **[`site/`](site/)** — static web explainer published at [instinct.lucent.tools](https://instinct.lucent.tools/) (no build step).
- **[`EXPLAINER.md`](EXPLAINER.md)** and **[`tex/explainer.pdf`](tex/explainer.pdf)** — self-contained 8-page pre-paper explainer with all six figures, covering the unified 4-layer architecture across `melody-hash` (hearing), `humor-hash` (humor), and `instinct-map` (human emotion, narrative transitions, and composite desires).
- **[`CLAIMS.md`](CLAIMS.md)** — claim-by-claim ledger mapping all 19 major empirical statements (`M1–M6`, `H1–H6`, `E1–E7`) to their exact script, recorded log, trained result, null baseline, and honest pass/partial/miss status.
- **[`WRITEUP.md`](WRITEUP.md)**, **[`NOTEBOOK.md`](NOTEBOOK.md)**, and **[`THEORY.md`](THEORY.md)** — full laboratory notebook and technical writeup of Entries 1–6.
- **[`entry1_periodic_table.py`](entry1_periodic_table.py) – [`entry6_temporal_and_desires.py`](entry6_temporal_and_desires.py)**, **[`anchors_lib.py`](anchors_lib.py)**, **[`entry5_anchors4.py`](entry5_anchors4.py)**, **[`fetch_emotions.py`](fetch_emotions.py)** — reproducible experiment scripts, with full recorded outputs in [`results/log_entry1.txt`](results/log_entry1.txt)–[`results/log_entry6.txt`](results/log_entry6.txt).
- **[`figures.py`](figures.py)** and **[`figs/`](figs/)** — generates all six figures (`fig1_architecture` through `fig6_development_and_crossdomain`) directly from the committed `results/anchors25_*.npz` matrices and recorded logs.

## Headline measurements

| Result | Measurement | Null / Control | Log |
|---|---|---|---|
| **200-byte biological basis** (25 zero-emotion-label 64-bit MLP anchors, 32 emotions) | `0.853` Mistral (`81.0%` of 4,096-D), `0.832` OLMo-2 (`76.7%`); cross-family `r = +0.903` | 25 random 64-bit `0.723 / 0.668`; untrained `naive` `0.521` | `results/log_entry5.txt` |
| **Neutral-news Plato's Key** (4 unrelated base families, 1,800 neutral headlines) | `KeyCos = +0.747`, zero-train anchors `98.7%`, 32-emotion table `95.2%`, 2-hop `99.2%` | Wrong-Key `0.477`; Trained → `naive` `0.509` | `results/log_entry3.txt` |
| **Hierarchical Layer-3 meta-emotions** (strictly on 10 Layer-2 outputs, zero training) | `0.851 / 0.847` across 8 unseen meta-emotions (`Schadenfreude 0.90/0.95`, `Moral Outrage 1.00`) | `naive` `0.594` (`Dark Humor` nonlinear `min()` `0.653` vs `0.407`) | `results/log_entry2.txt` |
| **Consensus vs. Anti-Consensus showdown** (8 rounds, zero training `±1`) | `8/8` wins in Mistral (`0.603 → 0.755`) & `8/8` in OLMo-2 (`0.569 → 0.736`) | `naive` `3/8` (`0.507 vs 0.487`) | `results/log_entry5.txt` |
| **Live causal emotion steering & ablation** (4×4 double dissociation on `THR, GOAL, CONTAM, OPEN`) | Steering diagonal `+0.575 / +0.399` nats vs. off-diagonal `−0.087 / −0.260`; `8/8` ablation drops (`news |ΔNLL| ≤ 0.004`) | 5× layer+RMS-matched random near `0.00` | `results/log_entry8.txt` |
| **Zero-affect-word stories & disjoint Bank A↔B** (`1,443` pure-situation ED stories; disjoint prompts) | Zero-affect AUC `0.858 / 0.824 / 0.852` (`83% / 76% / 83%` of 4,096-D); `8/8` Bank A→B `0.98–1.00` | TF-IDF BoW `0.820`; 10× matched random `0.719 / 0.682` | `results/log_entry7.txt`, `log_entry8.txt` |
| **Neutral `PAST` vs. Past-Free Sanctuary** (`EmpatheticDialogues` nostalgia, all 3 families) | Past-free Sanctuary `0.791 / 0.763 / 0.793` beats strictly neutral historical `PAST` (`0.606 / 0.630 / 0.586`) | `2×2` factorial `SMALL_WORLD` `0.93 / 0.98` vs. `0.507` BoW | `results/log_entry7.txt`, `log_entry8.txt` |
| **Dense Plato's Key → Sparse MLP Bridge** (strictly `COH`-disjoint neutral news, 3 families) | Disjoint Plato vs. 300× Wrong-Key (`0.500 ± .014`); rotated Model A dense vs. Model B Bank-B sparse `r = +0.58` to `+0.93` | 300× random orthogonal rotations `0.5001 ± 0.0139` | `results/log_entry8.txt` |
| **Temporal transitions `Δ(t)` & Desires** (70 narratives + 40 desire scenes) | `STATE + Δ(t)` `0.877 / 0.911` (`71–80%` 7-way Top-1); unsupervised `||Δ||` `0.81–0.91`; Desires `0.80 / 0.81` | Static `Epiphany > FakeProf` `0.01 / 0.40`; `naive` `0.537 / 0.507` | `results/log_entry6.txt` |

## Reproducing the figures and PDF

```bash
python3 figures.py
cd tex && pdflatex explainer.tex && pdflatex explainer.tex
```

Running Entries 1–6 end-to-end requires a GPU (tested on a single RTX 4090) and local/HuggingFace weights for frozen zero-RLHF base models (`mistralai/Mistral-7B-v0.1`, `allenai/OLMo-2-1124-7B`, `Qwen/Qwen3-8B-Base`, `EleutherAI/pythia-6.9b`, `EleutherAI/pythia-1.4b`). Fetch corpora first via `python3 fetch_emotions.py`.

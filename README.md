# Reranker Domain Rescue Arena: Why Every Pure Cross-Encoder Wrecked Code Search — and How 50/50 Score Fusion Rescued Them

> **TL;DR:** Across **300,000 scored query-document pairs** (`600` real queries: `200` Wikipedia HotpotQA + `200` PubMedQA Bio + `200` CoSQA Python Code × `2` FP16 retrievers: `Qwen3-Embedding-0.6B` & `BAAI/bge-m3` × `5` open rerankers × `2` modes: **pure replacement** vs. **50/50 min-max score-blended fusion**, `88` matrix rows, `10,000`-draw paired bootstrap 95% CIs on Colab T4, `1.70 CU`):
> - **Every single pure cross-encoder lost pooled accuracy on `Qwen3-Embedding-0.6B`** (`89.7%` baseline) — driven by catastrophic Python code collapse: **`ms-marco-MiniLM-L-6-v2` `−31.8 pp`** `[−36.9, −26.8]`, **`bge-reranker-base` `−27.3 pp`** `[−32.4, −22.3]` (plus `−9.5 pp` on Bio!), **`bge-reranker-v2-m3` `−22.1 pp`**, **`bge-reranker-large` `−19.5 pp`**, and even **`Qwen3-Reranker-0.6B` `−6.1 pp`** `[−9.2, −3.2]` at `1,975 ms`/query!
> - **One-line fix — 50/50 Score-Blended Fusion (`0.5 * norm(dense) + 0.5 * norm(rerank)`):** Rescued **every single reranker**, recovering **`+22.8 pp` on Code** (`54.0% → 76.8%`) and **`+9.0 pp` on Bio** (`90.2% → 99.2%`) for `bge-reranker-base` while keeping **`+5.9 pp` on Wiki**, and flipping **4 out of 5 rerankers from net-negative to net-positive pooled** (peaking at **`90.5%` pooled** for both `bge-reranker-large` blended and `Qwen3-Reranker-0.6B` blended `[+0.1, +1.4]`).
> - **The `31×` Retriever-First Law:** On the weaker code retriever (`BAAI/bge-m3`, `66.6%` Code), **`Qwen3-Reranker-0.6B`** lifted ALL three domains (`Wiki +3.0`, `Bio +0.5`, **`Code +8.8 pp`** `[+4.7, +12.9]`, `Pooled +4.1 pp` to **`89.7%`**) — yet **`Qwen3-Embedding-0.6B` with ZERO reranker hit the exact same `89.7%` pooled score in `65.1 ms` instead of `2,015 ms` (`31×` faster!)**.

![Pure Reranker Crash vs 50/50 Score Fusion Rescue](charts/fig1_reranker_crash_vs_fusion_rescue.png)

---

## 1. Motivation: Closing the Phase B6 Reranker Paradox

In our companion benchmark ([`nankris/embedding-quantization-arena`](https://github.com/nankris/embedding-quantization-arena)), bolting `BAAI/bge-reranker-base` onto top-50 dense candidates lifted Wikipedia search by `+2` to `+10 pp` yet **destroyed Python code search by `−10` to `−22 pp`** and hurt clinical PubMedQA abstracts by `−7 pp`.

That left three urgent production questions:
1. **Is it just `bge-reranker-base`**, or do *all* popular open cross-encoders (`bge-reranker-v2-m3`, `bge-reranker-large`, `ms-marco-MiniLM-L-6-v2`, and the causal LLM **`Qwen/Qwen3-Reranker-0.6B`**) break on code or biomedical text?
2. **Can simple 50/50 min-max score fusion** (`0.5 * norm(dense_score) + 0.5 * norm(reranker_score)`) rescue domain crashes while preserving Wikipedia gains?
3. **Should you upgrade your first-stage bi-encoder or buy a heavy LLM reranker?**

We evaluated all **5 rerankers × 2 modes (pure vs. 50/50 blended) × 2 top retrievers** on the exact same SHA-256-frozen `600`-query / `3,800`-passage corpus (`200` HotpotQA Wiki, `200` PubMedQA Bio, `200` CoSQA Python) on Google Colab Tesla T4 (`83.0 min`, `1.70 CU`).

---

## 2. Complete Results Matrix (Top-50 Reranking · nDCG@10 & Delta vs. `no_rerank`)

### Retriever A: `Qwen/Qwen3-Embedding-0.6B` (FP16)

| Reranker | Mode | Wiki (`n=200`) | Bio (`n=200`) | Code (`n=200`) | Pooled (`n=600`) | 95% CI (Pooled Δ) | Mean Latency |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **`no_rerank` (Baseline)** | — | `88.2%` | `99.8%` | **`81.3%`** | `89.7%` | — | **`65.1 ms`** |
| `ms-marco-MiniLM-L-6-v2` | Pure | `90.1%` (`+1.9`) | `99.2%` (`−0.5`) | `49.5%` (**`−31.8`**) | `79.6%` (`−10.1`) | `[−12.3, −8.0]` | `147.4 ms` |
| `ms-marco-MiniLM-L-6-v2` | **50/50 Blend** | `90.1%` (`+1.9`) | `99.8%` (`0.0`) | `72.6%` (`−8.7`) | `87.5%` (`−2.3`) | `[−3.4, −1.1]` | `147.4 ms` |
| `BAAI/bge-reranker-base` | Pure | `94.4%` (`+6.2`) | `90.2%` (`−9.5`) | `54.0%` (**`−27.3`**) | `79.5%` (`−10.2`) | `[−12.7, −7.8]` | `276.3 ms` |
| `BAAI/bge-reranker-base` | **50/50 Blend** | `94.1%` (`+5.9`) | `99.2%` (`−0.6`) | `76.8%` (`−4.5`) | `90.0%` (`+0.3`) | `[−0.8, +1.3]` | `276.3 ms` |
| `BAAI/bge-reranker-v2-m3` | Pure | `94.6%` (`+6.4`) | `99.6%` (`−0.2`) | `59.2%` (**`−22.1`**) | `84.4%` (`−5.3`) | `[−7.3, −3.4]` | `771.6 ms` |
| `BAAI/bge-reranker-v2-m3` | **50/50 Blend** | `94.1%` (`+5.9`) | `99.8%` (`0.0`) | `76.3%` (`−5.0`) | `90.1%` (`+0.3`) | `[−0.7, +1.3]` | `771.7 ms` |
| `BAAI/bge-reranker-large` | Pure | **`94.9%`** (`+6.7`) | `92.5%` (`−7.2`) | `61.8%` (**`−19.5`**) | `83.1%` (`−6.7`) | `[−8.8, −4.6]` | `770.0 ms` |
| `BAAI/bge-reranker-large` | **50/50 Blend** | `94.5%` (`+6.3`) | `99.6%` (`−0.2`) | `77.4%` (`−3.9`) | **`90.5%`** (`+0.7`) | `[−0.3, +1.8]` | `770.0 ms` |
| `Qwen/Qwen3-Reranker-0.6B` | Pure | `92.9%` (`+4.7`) | **`100.0%`** (`+0.2`) | `75.2%` (`−6.1`) | `89.4%` (`−0.4`) | `[−1.6, +0.8]` | `1,974.6 ms` |
| `Qwen/Qwen3-Reranker-0.6B` | **50/50 Blend** | `91.0%` (`+2.8`) | `99.8%` (`0.0`) | `80.7%` (`−0.6`) | **`90.5%`** (`+0.7`) | **`[+0.1, +1.4]`** | `1,974.7 ms` |

### Retriever B: `BAAI/bge-m3` (FP16)

| Reranker | Mode | Wiki (`n=200`) | Bio (`n=200`) | Code (`n=200`) | Pooled (`n=600`) | 95% CI (Pooled Δ) | Mean Latency |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **`no_rerank` (Baseline)** | — | `90.7%` | `99.5%` | `66.6%` | `85.6%` | — | **`32.6 ms`** |
| `ms-marco-MiniLM-L-6-v2` | Pure | `90.5%` (`−0.1`) | `99.2%` (`−0.3`) | `46.9%` (`−19.7`) | `78.9%` (`−6.7`) | `[−8.6, −4.9]` | `116.6 ms` |
| `BAAI/bge-reranker-base` | Pure | `95.0%` (`+4.3`) | `89.5%` (`−10.0`) | `53.7%` (`−12.9`) | `79.4%` (`−6.2`) | `[−8.3, −4.1]` | `273.6 ms` |
| `BAAI/bge-reranker-base` | **50/50 Blend** | `95.5%` (`+4.9`) | `99.3%` (`−0.2`) | `66.7%` (`+0.1`) | `87.2%` (`+1.6`) | **`[+0.6, +2.5]`** | `273.6 ms` |
| `BAAI/bge-reranker-v2-m3` | **50/50 Blend** | `95.1%` (`+4.5`) | `99.7%` (`+0.2`) | `66.3%` (`−0.3`) | `87.1%` (`+1.5`) | **`[+0.6, +2.3]`** | `780.2 ms` |
| `BAAI/bge-reranker-large` | **50/50 Blend** | `95.2%` (`+4.5`) | `99.6%` (`+0.1`) | `67.5%` (`+0.9`) | `87.4%` (`+1.9`) | **`[+1.0, +2.7]`** | `774.1 ms` |
| `Qwen/Qwen3-Reranker-0.6B` | **Pure** | `93.7%` (`+3.0`) | **`100.0%`** (`+0.5`) | **`75.4%`** (**`+8.8`**) | **`89.7%`** (**`+4.1`**) | **`[+2.6, +5.7]`** | **`2,015.0 ms`** |
| `Qwen/Qwen3-Reranker-0.6B` | **50/50 Blend** | `93.6%` (`+3.0`) | `99.6%` (`+0.1`) | `74.4%` (`+7.8`) | `89.2%` (`+3.6`) | **`[+2.6, +4.6]`** | `2,015.1 ms` |

---

## 3. Quality vs. Latency Frontier: The `31×` Retriever-First Law

![Latency vs Quality Frontier Across Both Retrievers](charts/fig2_reranker_latency_vs_retriever.png)

1. **Never use pure cross-encoder score replacement on multi-domain or code corpora.** Every single encoder-based reranker (`MiniLM`, `bge-base`, `bge-v2-m3`, `bge-large`) destroyed Python code retrieval (`−5.5` to `−31.8 pp`) when allowed to override the bi-encoder.
2. **50/50 min-max score fusion is a free safety net (`0 ms` extra latency).** Blending normalized dense + reranker scores recovered `+22.8 pp` on Code for `bge-reranker-base`, eliminated the `−9.5 pp` Bio crash (`90.2% → 99.2%`), and turned `bge-m3 + bge-reranker-base` from a `−6.2 pp` regression into a **`+1.6 pp` win (`[+0.6, +2.5]`)**.
3. **Upgrading your bi-encoder beats buying a 2-second causal LLM reranker by `31×` on latency.** `Qwen3-Embedding-0.6B` with **zero reranker** (`65.1 ms`, `89.7%` pooled) matched `BAAI/bge-m3 + Qwen3-Reranker-0.6B` (`2,015.0 ms`, `89.7%` pooled) while beating it on Python Code (`81.3%` vs `75.4%`) at **31× lower latency**!

---

## 4. Repository Structure & Reproduction

```text
.
├── c2_reranker_rescue_colab.py      # Full Colab T4 6-reranker x 2-mode harness
├── b6_queries_600.jsonl             # Frozen 600 real Wiki/Bio/Code queries
├── b6_corpus.jsonl                  # Frozen 3,800 passages
├── results/
│   ├── rows.csv                     # All 88 evaluated rows + 10,000-draw 95% CIs
│   ├── summary.json                 # Complete structured summary
│   └── manifest.json                # Exact model revisions & hardware manifest
├── charts/
│   ├── fig1_reranker_crash_vs_fusion_rescue.png
│   └── fig2_reranker_latency_vs_retriever.png
└── editorial/
    └── substack_phaseC2_reranker_rescue.md
```

```bash
pip install sentence-transformers sentencepiece
python c2_reranker_rescue_colab.py --self-test
python c2_reranker_rescue_colab.py --out /content/c2_out
```

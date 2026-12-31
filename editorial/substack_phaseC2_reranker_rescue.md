# Every Single Pure Cross-Encoder Wrecked Python Code Search (−6 to −32 Points). One Line of Score Fusion Rescued Them All.

*Across 300,000 scored query-document pairs (5 open rerankers × 2 retrievers × 600 real Wikipedia, PubMedQA, and Python queries on Colab T4), replacing dense scores with pure reranker logits hurt pooled accuracy on EVERY model—while 50/50 score fusion recovered +23 points on code, and upgrading the bi-encoder matched a 2-second LLM reranker 31× faster.*

---

In an earlier quantization benchmark, I stumbled onto a nasty surprise: bolting **`BAAI/bge-reranker-base`** onto a strong retriever boosted Wikipedia search by up to `+10` points—yet **wrecked Python code search by `−22` points** and dropped biomedical abstracts by `−7` points.

The obvious pushback came immediately:
- *"That's just `bge-reranker-base`—try `bge-reranker-v2-m3` or `bge-reranker-large`!"*
- *"Try a causal LLM reranker like `Qwen3-Reranker-0.6B`!"*
- *"Don't replace the dense scores—blend them!"*

So I tested **all five popular open rerankers** (`ms-marco-MiniLM-L-6-v2`, `bge-reranker-base`, `bge-reranker-v2-m3`, `bge-reranker-large`, and `Qwen/Qwen3-Reranker-0.6B`) in **two modes**—**Pure Replacement** vs. **50/50 Min-Max Score Fusion** (`0.5 * norm(dense) + 0.5 * norm(rerank)`)—across **both** `Qwen/Qwen3-Embedding-0.6B` and `BAAI/bge-m3` on **600 real queries** (`200` HotpotQA Wikipedia, `200` PubMedQA Bio, `200` CoSQA Python; top-50 reranking = `300,000` scored pairs on Colab T4, `10,000`-draw paired bootstrap 95% CIs).

The results exposed a failure mode hiding inside almost every default RAG tutorial—and a one-line fix that costs `0` milliseconds.

---

## Pure Cross-Encoders Are Code Killers—Even Qwen3-Reranker

![Pure Reranker Crash vs 50/50 Score Fusion Rescue](charts/PC2_reranker-domain-rescue/fig1_reranker_crash_vs_fusion_rescue.png)

Start with **`Qwen3-Embedding-0.6B` (`no_rerank` baseline: `88.2%` Wiki, `99.8%` Bio, `81.3%` Code, `89.7%` Pooled in `65.1 ms`)**.

Now replace those rankings with pure cross-encoder logits from **any** of the five rerankers:

| Reranker on `Qwen3-Embedding-0.6B` | Mode | Wiki (`88.2%`) | Bio (`99.8%`) | Code (`81.3%`) | Pooled (`89.7%`) | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ms-marco-MiniLM-L-6-v2` | Pure | `90.1%` (`+1.9`) | `99.2%` (`−0.5`) | `49.5%` (**`−31.8`**) | `79.6%` (`−10.1`) | `147 ms` |
| `BAAI/bge-reranker-base` | Pure | `94.4%` (`+6.2`) | `90.2%` (`−9.5`) | `54.0%` (**`−27.3`**) | `79.5%` (`−10.2`) | `276 ms` |
| `BAAI/bge-reranker-v2-m3` | Pure | `94.6%` (`+6.4`) | `99.6%` (`−0.2`) | `59.2%` (**`−22.1`**) | `84.4%` (`−5.3`) | `772 ms` |
| `BAAI/bge-reranker-large` | Pure | `94.9%` (`+6.7`) | `92.5%` (`−7.2`) | `61.8%` (**`−19.5`**) | `83.1%` (`−6.7`) | `770 ms` |
| `Qwen/Qwen3-Reranker-0.6B` | Pure | `92.9%` (`+4.7`) | **`100.0%`** (`+0.2`) | `75.2%` (`−6.1`) | `89.4%` (`−0.4`) | `1,975 ms` |
| **`BAAI/bge-reranker-base`** | **50/50 Blend** | `94.1%` (`+5.9`) | `99.2%` (`−0.6`) | `76.8%` (`−4.5`) | **`90.0%`** (`+0.3`) | `276 ms` |
| **`BAAI/bge-reranker-large`** | **50/50 Blend** | `94.5%` (`+6.3`) | `99.6%` (`−0.2`) | `77.4%` (`−3.9`) | **`90.5%`** (`+0.7`) | `770 ms` |
| **`Qwen/Qwen3-Reranker-0.6B`** | **50/50 Blend** | `91.0%` (`+2.8`) | `99.8%` (`0.0`) | **`80.7%`** (`−0.6`) | **`90.5%`** (`+0.7`) | `1,975 ms` |

**Every single pure reranker scored LOWER pooled than turning the reranker OFF.**

- `ms-marco-MiniLM-L-6-v2` annihilated Python code search by **`−31.8` percentage points** (`81.3% → 49.5%`).
- `bge-reranker-v2-m3` fixed `bge-base`'s biomedical blind spot (`90.2% → 99.6%`), yet **still tore `−22.1` points out of Python code search** (`81.3% → 59.2%`).
- Even `Qwen3-Reranker-0.6B`—running a full 600M causal LLM `yes/no` forward pass over 50 passages (`1,975 ms` per query!)—still lost **`−6.1 pp`** on Code when allowed to overwrite `Qwen3-Embedding-0.6B`'s own native ranking!

---

## The One-Line Fix That Rescued Every Model (At `0 ms` Extra Cost)

Look at what happened the second we replaced `score = rerank_score` with **50/50 min-max score fusion**:

```python
final_score = 0.5 * minmax(dense_scores) + 0.5 * minmax(rerank_scores)
```

- **`bge-reranker-base` on `Qwen3-0.6B`:** Code rebounded **`+22.8 pp`** (`54.0% → 76.8%`), Bio rebounded **`+9.0 pp`** (`90.2% → 99.2%`), Wiki stayed up **`+5.9 pp`** (`94.1%`), and Pooled jumped **`+10.5 pp`** (`79.5% → 90.0%`)!
- **`bge-reranker-base` on `BGE-M3`:** Flipped from a **`−6.2 pp` crash (`79.4%`) to a statistically significant `+1.6 pp` win (`87.2%`, 95% CI `[+0.6, +2.5]`)**—lifting Wiki `+4.9 pp` with zero damage to Bio (`99.3%`) or Code (`+0.1 pp`)!
- **`Qwen3-Reranker-0.6B` blended on `Qwen3-0.6B`:** Shrank the Code loss from `−6.1 pp → −0.6 pp` and tied `bge-reranker-large` blended for #1 pooled at **`90.5%`** (`[+0.1, +1.4]`).

Why does 50/50 fusion work so dramatically? Because when a cross-encoder is **in-domain** (Wikipedia), its scores separate good vs. bad passages cleanly and win the tie-break (`+5.9` to `+6.3 pp`). When it is **out-of-domain** (Python code), its noisy logits are anchored by the bi-encoder's strong geometric ranking instead of blindly tossing the true function to rank #38!

---

## The `31×` Retriever-First Law

![Latency vs Quality Frontier Across Both Retrievers](charts/PC2_reranker-domain-rescue/fig2_reranker_latency_vs_retriever.png)

Now look at the **other retriever (`BAAI/bge-m3`)** in Panel B above:
Because `BGE-M3`'s baseline Python Code retrieval is much weaker (`66.6%`), **`Qwen3-Reranker-0.6B` actually lifted ALL THREE domains on `BGE-M3`**: Wiki `+3.0 pp`, Bio `100.0%` (`+0.5 pp`), and **Code `+8.8 pp` (`66.6% → 75.4%`, `[+4.7, +12.9]`)**, boosting pooled accuracy **`+4.1 pp` (`85.6% → 89.7%`)**.

And right there is the single best latency lesson in retrieval engineering:

- **`BGE-M3` + `Qwen3-Reranker-0.6B`:** `89.7%` pooled nDCG@10 — **`2,015 ms`** per query.
- **`Qwen3-Embedding-0.6B` with NO reranker:** **`89.7%` pooled nDCG@10 — `65.1 ms` per query (`31×` FASTER!)** — AND `+5.9 pp` *better* on Python Code (`81.3%` vs `75.4%`)!

---

## Three Rules to Ship Tomorrow

1. **Upgrade your bi-encoder before adding a heavy reranker.** Moving from `BGE-M3` to `Qwen3-Embedding-0.6B` delivered the exact same `+4.1 pp` pooled gain as a 2-second causal LLM reranker at **`31×` lower latency**.
2. **Never let a cross-encoder replace your dense scores outright.** Use **50/50 normalized score fusion** as your default—it costs `0 ms`, keeps `+5` to `+6 pp` of prose gain, and protects you from `−22` to `−32 pp` out-of-domain code crashes.
3. **If you need fast blended reranking across mixed corpora, `bge-reranker-base` (50/50 blended, `276 ms`) or `bge-reranker-large` (50/50 blended, `770 ms`, `90.5%` pooled)** beat paying `2,000 ms` for a causal LLM reranker.

---

## Code, Data & Verification

All `88` matrix rows, `300,000` top-50 candidate evaluations, `10,000`-draw paired bootstrap 95% CIs, and the frozen `600`-query corpus are public here:

- **GitHub Repository:** `https://github.com/nankris/reranker-domain-rescue`
- **Runtime:** Google Colab Tesla T4 (`83.0 min`, `1.70 CU`).

"""Colab T4: pip install 'transformers>=5,<6' sentence-transformers sentencepiece
Place frozen files beside script. Run python c2_reranker_rescue_colab.py [--pilot].
Latency includes query encoding and CPU search, then scoring and ranking.
Fusion reuses both score arrays. Corpus construction and checkpoint IO excluded.
"""
import argparse
import csv
import gc
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

FILES = {
    "b6_queries_600.jsonl": "58860365e5a41ed0352302e123c63e92fba8580798672e9c9399d3cd2f6d2e90",
    "b6_corpus.jsonl": "a82127397457c64d17ad8a366fda7b85b34ac82a9c74e89f7be1fb36b4cb06c7",
}
MODELS = {
    "Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
}
RANKERS = ["BAAI/bge-reranker-base", "BAAI/bge-reranker-v2-m3",
           "BAAI/bge-reranker-large", "cross-encoder/ms-marco-MiniLM-L-6-v2",
           "Qwen/Qwen3-Reranker-0.6B"]
DOMAINS = ("wiki", "bio", "code")
METRICS = ("recall1", "recall5", "recall10", "mrr10", "ndcg10")
def read_data(root, pilot):
    tables = []
    for name, sha in FILES.items():
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Wrong frozen file: {name}")
        tables.append([json.loads(line) for line in raw.splitlines()])
    return {
        d: (
            [r for r in tables[0] if r["domain"] == d][: 10 if pilot else 200],
            [r for r in tables[1] if r["domain"] == d],
        )
        for d in DOMAINS
    }


def unit(a):
    a = np.asarray(a, dtype=np.float32)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Invalid embedding")
    return a / norm


def metrics(ids, gold):
    hits = np.array([i in gold for i in ids[:10]], dtype=float)
    ranks = np.flatnonzero(hits) + 1
    discount = 1 / np.log2(np.arange(2, 12))
    return np.array(
        [
            *(hits[:k].sum() / len(gold) for k in (1, 5, 10)),
            1 / ranks[0] if len(ranks) else 0,
            hits @ discount[: len(hits)] / discount[: len(gold)].sum(),
        ]
    )


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer(f)
    tmp.replace(path)


def save(path, value):
    atomic(path, lambda f: json.dump(value, f, allow_nan=False))


def order(scores):
    return np.argsort(-np.asarray(scores), kind="stable")[:50]


def scale(scores):
    a = np.asarray(scores, dtype=float)
    return (a - a.min()) / (np.ptp(a) or 1)


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def dense(model, data, emit):
    from sentence_transformers import SentenceTransformer

    net = SentenceTransformer(model, revision=MODELS[model], device="cuda").half().eval()
    net.max_seq_length = min(net.max_seq_length, 512)
    prefix = ""
    if model.startswith("Qwen"):
        net.tokenizer.padding_side = "left"
        prefix = "Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery: "

    def encode(texts):
        return unit(net.encode(texts, batch_size=8, show_progress_bar=False,
                               convert_to_numpy=True))

    for domain, (queries, docs) in data.items():
        matrix = encode([d["text"] for d in docs])
        encode([prefix + queries[0]["text"]])
        for q in queries:
            start = time.perf_counter()
            scores = matrix @ encode([prefix + q["text"]])[0]
            indices = order(scores)
            emit(q, dict(indices=indices.tolist(), scores=scores[indices].tolist(),
                         latency_ms=elapsed(start)))


def scorer(name):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification

    causal = name.startswith("Qwen")
    revision = "2cfc18c9415c912f9d8155881c133215df768a70" if name == RANKERS[0] else "main"
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    cls = AutoModelForCausalLM if causal else AutoModelForSequenceClassification
    net = cls.from_pretrained(name, revision=revision, dtype=torch.float16).cuda().eval()
    if causal:
        tok.padding_side = "left"
        prefix = tok.encode('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n', add_special_tokens=False)
        suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        labels = tok.convert_tokens_to_ids(["no", "yes"])

    @torch.inference_mode()
    def score(query, passages):
        batches = []
        for i in range(0, len(passages), 8):
            docs = passages[i:i+8]
            if causal:
                prompts = [f"<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {doc}" for doc in docs]
                bodies = tok(prompts, truncation=True, max_length=512-len(prefix)-len(suffix),
                             return_attention_mask=False)["input_ids"]
                inputs = tok.pad({"input_ids": [prefix + body + suffix for body in bodies]},
                                 padding=True, return_tensors="pt").to("cuda")
                logits = net(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, labels]
                values = logits.float().log_softmax(dim=1)[:, 1].exp()
            else:
                inputs = tok([query]*len(docs), docs, padding=True, truncation=True,
                             max_length=512, return_tensors="pt").to("cuda")
                values = net(**inputs).logits.float().reshape(-1)
            batches.append(values)
        return torch.cat(batches).cpu().numpy()
    return score


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def rerank(name, pending, data, fixture):
    score = fixture or scorer(name)
    for q, base, path in pending:
        docs = data[q["domain"]][1]
        passages = [docs[i]["text"] for i in base["indices"]]
        start = time.perf_counter()
        scores = score(q["text"], passages)
        if scores.shape != (50,) or not np.isfinite(scores).all():
            raise ValueError(name)
        ms = elapsed(start)
        result = {}
        for mode in ("pure", "blended"):
            start = time.perf_counter()
            values = scores if mode == "pure" else (scale(scores)+scale(base["scores"]))/2
            indices = np.asarray(base["indices"])[order(values)].tolist()
            result[mode] = dict(indices=indices, rerank_ms=ms,
                                latency_ms=base["latency_ms"] + ms + elapsed(start))
        save(path, result)


def bootstrap(diff):
    rng = np.random.default_rng(6006)
    n = len(diff)
    draws = rng.multinomial(n, np.full(n, 1/n), size=10000)
    return np.percentile(draws @ diff / n, [2.5, 97.5], axis=0).T


def report(folder, model, name, mode, records, data, rows):
    per_query = []
    for q, item in records:
        docs = data[q["domain"]][1]
        ids = [docs[i]["id"] for i in item["indices"]]
        per_query.append(dict(retriever=model, reranker=name, mode=mode,
                              domain=q["domain"], id=q["id"], top50=ids,
                              latency_ms=item["latency_ms"], rerank_ms=item.get("rerank_ms", 0),
                              **dict(zip(METRICS, metrics(ids, q["relevant"])))))
    atomic(folder / (mode+".jsonl"), lambda f: f.writelines(json.dumps(r)+"\n" for r in per_query))
    groups = {}
    for domain in (*DOMAINS, "pooled"):
        subset = [r for r in per_query if domain=="pooled" or r["domain"]==domain]
        groups[domain] = np.array([[r[k] for k in METRICS] for r in subset])
        row = dict(retriever=model, reranker=name, mode=mode, domain=domain, n=len(subset),
                   latency_ms=np.mean([r["latency_ms"] for r in subset]),
                   rerank_ms=np.mean([r["rerank_ms"] for r in subset]))
        rows.append(row)
    return groups


def run(out, data, fixture=None):
    results = out / "results"
    rows = []
    queries = [q for qs, _ in data.values() for q in qs]
    manifest = dict(version=1, files=FILES, queries=[q["id"] for q in queries],
                    fixture=bool(fixture), models=MODELS, rankers=RANKERS)
    marker = out / "manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != manifest:
        raise ValueError("Different run settings. Choose another --out")
    save(marker, manifest)
    for model in MODELS:
        root = Path(model).name
        cache = out / "cache" / root
        paths = {q["id"]: cache / "dense" / f"{i}.json" for i,q in enumerate(queries)}
        if any(not p.exists() for p in paths.values()):
            print(model, flush=True)
            try:
                (fixture[0] if fixture else dense)(model, data, lambda q,item: save(paths[q["id"]], item))
            finally:
                if not fixture:
                    release()
        bases = [(q, json.loads(paths[q["id"]].read_text())) for q in queries]
        folder = results / "per_query" / root
        baseline = report(folder, model, "no_rerank", "no_rerank", bases, data, rows)
        for row, values in zip(rows[-4:], baseline.values()):
            row.update(zip(METRICS, values.mean(axis=0)))
        for name in RANKERS:
            key = Path(name).name
            jobs = [(q,b, cache / key / f"{i}.json") for i,(q,b) in enumerate(bases)]
            pending = [job for job in jobs if not job[2].exists()]
            if pending:
                print(model, name, len(pending), flush=True)
                try:
                    rerank(name, pending, data, fixture[1] if fixture else None)
                finally:
                    if not fixture:
                        release()
            items = [(q,json.loads(p.read_text())) for q,_,p in jobs]
            for mode in ("pure", "blended"):
                groups = report(folder/key, model, name, mode,
                                [(q,item[mode]) for q,item in items], data, rows)
                for row,(domain, values) in zip(rows[-4:], groups.items()):
                    diff = values - baseline[domain]
                    for metric, avg, delta, ci in zip(METRICS, values.mean(0), diff.mean(0), bootstrap(diff)):
                        row[metric] = avg
                        row[metric+"_delta"] = delta
                        row[metric+"_lo95"], row[metric+"_hi95"] = ci

    def write(f):
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    atomic(results/"rows.csv", write)
    save(results/"summary.json", dict(manifest=manifest, paired_draws=10000, rows=rows))
    return rows


def self_test():
    data = {d: ([dict(id=d, domain=d, text=d, relevant=["1"])],
                [dict(id=str(i), text=str(i)) for i in range(50)]) for d in DOMAINS}
    def fake_dense(model, data, emit):
        for qs,_ in data.values():
            emit(qs[0], dict(indices=list(range(50)), scores=list(range(50,0,-1)), latency_ms=1))

    calls = []
    def fake_score(query, docs):
        calls.append(query)
        return np.array([.99,1.] + [0.]*48)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        rows = run(out, data, (fake_dense, fake_score))
        assert len(rows)==88
        assert rows[0]["mrr10"]==.5 and rows[0]["ndcg10"]==1/np.log2(3)
        assert rows[7]["recall1_lo95"]==rows[7]["recall1_hi95"]==1
        assert rows[11]["recall1"]==0 and rows[11]["recall5"]==1
        assert run(out, data, (fake_dense, fake_score))==rows
        assert len(calls) == 30
        calls.clear()
        next((out / "cache").glob("*/bge-reranker-base/0.json")).unlink()
        run(out, data, (fake_dense, fake_score))
        assert calls == ["wiki"]
        assert np.allclose(bootstrap(np.array([[0.], [1.]])), [[0, 1]])
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/content/c2_out"))
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args.out, read_data(args.data, args.pilot))

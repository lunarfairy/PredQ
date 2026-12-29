"""Build (true size, predicted size) pairs from public LLM prompt--response data.

Sizes are numbers of output tokens of the first assistant response (GPT-2
byte-pair encoding).  Two cheap predictors are trained on 80% of the
conversations and applied to the held-out 20%:

* ``text``   -- ridge regression of log(tokens) on hashed word uni/bigrams of
                the prompt plus log prompt length;
* ``length`` -- ridge regression of log(tokens) on log prompt length only.

Usage (from the repository root)::

    python scripts/prepare_llm_pairs.py --sharegpt PATH --alpaca PATH \
        --tokenizer PATH --out data/

Only numbers (token counts and predictions) are written; no text.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from tokenizers import Tokenizer

SEED = 20261224


def load_sharegpt(path):
    with open(path, "r", encoding="utf-8") as fh:
        conv = json.load(fh)
    prompts, responses = [], []
    for c in conv:
        turns = c.get("conversations") or []
        for i in range(len(turns) - 1):
            a, b = turns[i], turns[i + 1]
            if a.get("from") == "human" and b.get("from") == "gpt":
                p, r = (a.get("value") or "").strip(), (b.get("value") or "").strip()
                if p and r:
                    prompts.append(p)
                    responses.append(r)
                break
    return prompts, responses


def load_alpaca(path):
    with open(path, "r", encoding="utf-8") as fh:
        rows = json.load(fh)
    prompts, responses = [], []
    for r in rows:
        p = (r.get("instruction", "") + "\n" + r.get("input", "")).strip()
        o = (r.get("output") or "").strip()
        if p and o:
            prompts.append(p)
            responses.append(o)
    return prompts, responses


def count_tokens(tok, texts, batch=2048):
    out = np.empty(len(texts), dtype=np.int64)
    for i in range(0, len(texts), batch):
        enc = tok.encode_batch(texts[i:i + batch])
        out[i:i + len(enc)] = [len(e.ids) for e in enc]
    return out


def build_pairs(name, prompts, responses, tok):
    rng = np.random.default_rng(SEED)
    s = count_tokens(tok, responses)
    lp = count_tokens(tok, [p[:20000] for p in prompts])
    keep = s > 0
    prompts = [p for p, k in zip(prompts, keep) if k]
    s, lp = s[keep], lp[keep]
    n = s.size
    idx = rng.permutation(n)
    ntr = int(0.8 * n)
    tr, te = idx[:ntr], idx[ntr:]
    target = np.log(s.astype(float))
    hv = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 20, alternate_sign=False,
                           norm="l2", lowercase=True)
    Xtxt = hv.transform([p[:20000] for p in prompts])
    loglen = np.log1p(lp.astype(float))[:, None]
    Xfull = sparse.hstack([Xtxt, sparse.csr_matrix(np.hstack([loglen, loglen ** 2]))]).tocsr()
    ridge = Ridge(alpha=1.0, solver="sparse_cg", random_state=SEED)
    ridge.fit(Xfull[tr], target[tr])
    pred_text = np.exp(ridge.predict(Xfull[te]))
    Xlen = np.hstack([loglen, loglen ** 2])
    rl = Ridge(alpha=1e-6).fit(Xlen[tr], target[tr])
    pred_len = np.exp(rl.predict(Xlen[te]))
    df = pd.DataFrame({
        "size_tokens": s[te],
        "prompt_tokens": lp[te],
        "pred_text": np.maximum(pred_text, 1.0),
        "pred_length": np.maximum(pred_len, 1.0),
    })
    metrics = []
    for col in ("pred_text", "pred_length"):
        y = df[col].to_numpy()
        x = df["size_tokens"].to_numpy().astype(float)
        metrics.append({
            "dataset": name, "predictor": col.replace("pred_", ""),
            "n_train": int(ntr), "n_test": int(te.size),
            "mae_tokens": float(np.mean(np.abs(y - x))),
            "spearman": float(stats.spearmanr(x, y).statistic),
            "r2_log": float(1 - np.mean((np.log(y) - np.log(x)) ** 2) / np.var(np.log(x))),
            "within_2x": float(np.mean((y / x <= 2) & (x / y <= 2))),
            "median_size": float(np.median(x)), "mean_size": float(x.mean()),
            "scv_size": float(x.var() / x.mean() ** 2),
        })
    return df, metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sharegpt", required=True)
    ap.add_argument("--alpaca", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="data")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(a.tokenizer)
    if not hasattr(tok, "encode_batch"):          # tokenizers >= 1.0
        tok = tok.compile()
    allm = []
    for name, loader, path in (("sharegpt", load_sharegpt, a.sharegpt), ("alpaca", load_alpaca, a.alpaca)):
        p, r = loader(path)
        df, m = build_pairs(name, p, r, tok)
        df.to_csv(out / f"llm_pairs_{name}.csv", index=False)
        allm += m
    pd.DataFrame(allm).to_csv(out / "predictor_metrics.csv", index=False)
    return pd.DataFrame(allm)


if __name__ == "__main__":
    print(main())

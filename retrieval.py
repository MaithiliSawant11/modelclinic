"""Local notebook indexing, hybrid retrieval and issue-specific CodeBERT scoring."""

from functools import lru_cache
import json
import re

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from training.corpus import ISSUES
from model_assets import MODELS, model_source

VERSION = "minilm-l6-codebert-audit-1"
METHODS = ["Hybrid", "FTS5", "MiniLM", "CodeBERT"]


@lru_cache(maxsize=2)
def encoder(name):
    tokenizer = Tokenizer.from_file(str(MODELS / f"{name}.json"))
    pad = "<pad>" if name == "codebert" else "[PAD]"
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad), pad_token=pad)
    tokenizer.enable_truncation(max_length=192)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    net = ort.InferenceSession(model_source(name), sess_options=opts,
                               providers=["CPUExecutionProvider"])
    return tokenizer, net


def encode(name, texts):
    tokenizer, net = encoder(name)
    outputs = []
    for start in range(0, len(texts), 12):
        tokens = tokenizer.encode_batch(texts[start:start + 12])
        batch = {
            "input_ids": np.asarray([x.ids for x in tokens], dtype=np.int64),
            "attention_mask": np.asarray([x.attention_mask for x in tokens], dtype=np.int64),
        }
        outputs.append(net.run(None, batch)[0])
    return np.concatenate(outputs, axis=0).astype(np.float32)


def chunks_from_notebook(content):
    chunks = []
    for number, cell in enumerate(json.loads(content)["cells"], 1):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", ""))
        part, start = "", 1
        for line, text in enumerate(source.splitlines(keepends=True), 1):
            for offset in range(0, len(text), 360):
                piece = text[offset:offset + 360]
                if len(part) + len(piece) > 360 or line - start >= 12:
                    if part.strip():
                        chunks.append({"cell": number, "line": start, "source": part.rstrip()})
                    part, start = "", line
                part += piece
        if part.strip():
            chunks.append({"cell": number, "line": start, "source": part.rstrip()})
    return chunks


def embed(chunks):
    if not chunks:
        return
    texts = [chunk["source"] for chunk in chunks]
    vectors = encode("minilm", texts)
    scores = encode("codebert", texts)
    for item, vector, logits in zip(chunks, vectors, scores, strict=True):
        item.update(vector=vector.tobytes(), scores=logits.tobytes())


def issue_for(text):
    for index, pattern in [(3, r"metric|accurac|evaluat|recall|precision|f1|confusion|performance"),
                           (0, r"leak|scal|encod|transform|imput|preprocess|normaliz|standardiz"),
                           (1, r"split|partition|fold|holdout|train.test"),
                           (2, r"train|classif|model|fit\b")]:
        if re.search(pattern, text, flags=re.I):
            return ISSUES[index]
    return None


def search(history, run, query, method="Hybrid", issue=None, limit=5):
    chunks = history.read_chunks(run)
    if not chunks:
        return []
    issue = issue or issue_for(query)
    words = history.keywords(run, query) if method in ("Hybrid", "FTS5") else {}
    vector = encode("minilm", [query])[0] if method in ("Hybrid", "MiniLM") else None
    if method == "CodeBERT" and not issue:
        raise ValueError("Select an audit issue for CodeBERT.")
    max_weight = max(words.values(), default=1)
    matches = {}
    for chunk in chunks:
        keyword = words.get(chunk["id"], 0)
        semantic = float(chunk["vector"] @ vector) if vector is not None else 0
        logit = chunk["scores"][ISSUES.index(issue)] if issue else 0
        relevance = float(1 / (1 + np.exp(-logit))) if issue else 0
        if method == "FTS5" and not keyword:
            continue
        if method == "Hybrid":
            # Keep exact code terms prominent and add the issue score only for recognized topics.
            score = semantic + .33 * relevance + .4 * keyword / max_weight
        elif method == "MiniLM":
            score = semantic
        elif method == "FTS5":
            score = keyword
        else:
            score = relevance
        cell = chunk["cell"]
        if cell not in matches or score > matches[cell]["score"]:
            matches[cell] = {"run": run, "cell": cell, "line": chunk["line"],
                             "source": chunk["source"], "score": round(score, 5)}
    return sorted(matches.values(), key=lambda row: -row["score"])[:limit]

"""Exercise the real chat route without uploading any private notebooks or rows."""
import ast
import csv
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from assistant import explain
from chat_format import blocks
from dashboard import build_report
from retrieval import VERSION, chunks_from_notebook, embed
from storage import History


def example():
    # Data for this test is generated locally. Uploaded notebook code is never executed.
    cells = [
        {"cell_type": "markdown", "source": "Wine classifier"},
        {"cell_type": "code", "source": "from sklearn.datasets import load_wine\nfrom sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import StandardScaler\nfrom sklearn.neighbors import KNeighborsClassifier\n"
            "import numpy as np\nimport pandas as pd"},
        {"cell_type": "code", "source": "wine = load_wine(as_frame=True)\nX = wine.data.copy()\ny = wine.target.to_numpy()"},
        {"cell_type": "code", "source": "X = pd.concat([X] * 6, ignore_index=True)\ny = np.tile(y, 6)\nrows = np.arange(len(X))"},
        {"cell_type": "code", "source": "scaler = StandardScaler()\nX_scaled = scaler.fit_transform(X)\n"
            "X_train, X_test, y_train, y_test, train_rows, test_rows = train_test_split(X_scaled, y, rows, test_size=0.25, random_state=42, stratify=y)"},
        {"cell_type": "code", "source": "model = KNeighborsClassifier(n_neighbors=1)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)"},
    ]
    notebook = json.dumps({"cells": cells}).encode()
    inputs, labels = load_wine(return_X_y=True)
    X, y = np.tile(inputs, (6, 1)), np.tile(labels, 6)
    train, test = train_test_split(np.arange(len(X)), test_size=0.25, random_state=42, stratify=y)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([*range(X.shape[1]), "label", "partition", "prediction"])
    known = {tuple(X[i]): y[i] for i in train}
    for i in train:
        writer.writerow([*X[i], y[i], "train", ""])
    for i in test:
        writer.writerow([*X[i], y[i], "test", known[tuple(X[i])]])
    return notebook, output.getvalue().encode()


def verify(key, pause=16):
    notebook, data = example()
    report = build_report(notebook, data, "label", "partition", "prediction")
    if report["dataset"]["test_rows_with_train_feature_match"] != 267:
        raise RuntimeError("Wine fixture mismatch")
    with tempfile.TemporaryDirectory() as folder:
        history = History(Path(folder) / "verify.sqlite3")
        chunks = chunks_from_notebook(notebook)
        embed(chunks)
        run = history.save("wine.ipynb", "wine.csv", report, chunks, VERSION)
        turns = []
        for question in ("Can I trust the accuracy?", "What should I fix?",
                         "Give me the corrected Python code.", "Explain my complete audit in simple words."):
            if turns:
                time.sleep(pause)
            answer = explain(report, question, history, run, "Groq", key,
                             previous=turns[-1][0] if turns else "", conversation=turns)
            if answer["route"] != "Groq · RAG":
                print(question, answer["route"], answer["detail"], flush=True)
                return False
            parts = list(blocks(answer["text"]))
            samples = [v for kind, v in parts if kind != "markdown"]
            if "Python" in question:
                if len(samples) != 1 or "scaler.fit_transform(X_train)" not in samples[0] or (
                    "scaler.transform(X_test)" not in samples[0] or "train_rows, test_rows" not in samples[0]
                ):
                    return False
                ast.parse(samples[0])
            elif samples:
                return False
            print(question, "passed", flush=True)
            turns.append((question, answer))
    return True


if __name__ == "__main__":
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        sys.exit("Missing GROQ_API_KEY. Add the repository secret and rerun this workflow.")
    if not verify(key):
        sys.exit("Groq verification failed.")

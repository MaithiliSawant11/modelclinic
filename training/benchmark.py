"""Score the shipped quantized artifacts on entire held-out notebook families."""

from pathlib import Path
import tempfile
import json

from modelclinic import inspect_notebook
from retrieval import METHODS, embed, search, VERSION
from storage import History
from training.corpus import HOLDOUT, ISSUES, QUERIES


def benchmark():
    results = []
    with tempfile.TemporaryDirectory() as folder:
        history = History(Path(folder) / "test.sqlite")
        for name, family in HOLDOUT.items():
            cells = [{"cell": i, "line": 1, "source": code} for i, (_, code) in enumerate(family, 1)]
            report = inspect_notebook({"cells": [dict(cell_type="code", source=c["source"]) for c in cells]})
            embed(cells)
            run = history.save(name, "fixture", report, cells, VERSION)
            for idx, (issue, query) in enumerate(zip(ISSUES, QUERIES)):
                target = {i for i, (tags, _) in enumerate(family, 1) if str(idx) in tags}
                selected = {m: [x["cell"] for x in search(history, run, query, m, issue)] for m in METHODS}
                if idx == 0:
                    selected["AST"] = [finding[key]["cell"] for finding in report["findings"]
                                       for key in ("fit", "split")][:5]
                recall = {m: len(target.intersection(hits)) / len(target) for m, hits in selected.items()}
                results.append(dict(family=name, query=query, relevant=sorted(target), top5=selected, recall=recall))
    means = {}
    for method in METHODS + ["AST"]:
        scores = [item["recall"][method] for item in results if method in item["recall"]]
        means[method] = round(sum(scores)/len(scores), 4)
    return {"model": VERSION, "mean_recall_at_5": means, "cases": results}


if __name__ == "__main__":
    report = benchmark()
    print(report["mean_recall_at_5"])
    Path(__file__).with_name("results.json").write_text(json.dumps(report, indent=2))

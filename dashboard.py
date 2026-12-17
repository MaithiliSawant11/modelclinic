"""Build one session-local report from notebook and CSV bytes."""

import csv
import io
import json

from modelclinic import inspect_csv, inspect_notebook


def csv_stream(data):
    return io.StringIO(data.decode("utf-8-sig"), newline="")


def headers(data):
    names = next(csv.reader(csv_stream(data), strict=True), [])
    if len(names) < 3 or any(not name.strip() for name in names):
        raise ValueError("Use a header with a feature, a target and a partition column.")
    if len(set(names)) != len(names):
        raise ValueError("Each CSV column needs a unique name.")
    return names


def build_report(notebook_bytes, csv_bytes, target, split, prediction):
    try:
        notebook = json.loads(notebook_bytes.decode("utf-8-sig"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Choose a valid UTF-8 Jupyter notebook (.ipynb).") from exc
    code = inspect_notebook(notebook)
    for finding in code["findings"]:
        for field in ("fit", "split"):
            ref = finding[field]
            source = notebook["cells"][ref["cell"] - 1]["source"]
            lines = "".join(source).split("\n")
            ref["snippet"] = lines[ref["line"] - 1][:500]
    dataset = inspect_csv(csv_stream(csv_bytes), target, split, prediction, detailed=True)
    return {
        "inputs": {"target": target, "split": split, "prediction": prediction},
        "notebook": code,
        "dataset": dataset,
    }

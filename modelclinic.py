"""Evidence-producing diagnostics for Python classification experiments."""

import argparse
import ast
from collections import Counter
import csv
import json
from pathlib import Path


def audit_notebook(path):
    with path.open(encoding="utf-8") as stream:
        return inspect_notebook(json.load(stream))


def inspect_notebook(notebook):
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("Expected a Jupyter notebook with a cells list.")

    assignments = {}
    split_names = set()
    findings = []
    skipped_cells = []
    for number, cell in enumerate(notebook["cells"], start=1):
        if not isinstance(cell, dict):
            raise ValueError(f"Invalid notebook cell {number}.")
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list) and all(isinstance(line, str) for line in source):
            source = "".join(source)
        if not isinstance(source, str):
            raise ValueError(f"Invalid source in notebook cell {number}.")
        try:
            parsed = ast.parse(source)
        except SyntaxError:
            skipped_cells.append(number)
            continue
        for node in parsed.body:
            if isinstance(node, ast.ImportFrom) and node.module == "sklearn.model_selection":
                for alias in node.names:
                    if alias.name == "train_test_split":
                        split_names.add(alias.asname or alias.name)
            if not isinstance(node, ast.Assign):
                continue
            value = node.value
            if isinstance(value, ast.Call):
                function = value.func
                if (
                    isinstance(function, ast.Name)
                    and function.id in split_names
                    and value.args
                    and isinstance(value.args[0], ast.Name)
                ):
                    evidence = assignments.get(value.args[0].id)
                    if evidence:
                        findings.append({
                            "check": "pre_split_fit_transform",
                            "status": "review",
                            "fit": evidence,
                            "split": {"cell": number, "line": node.lineno},
                            "explanation": (
                                "The split receives the output of fit_transform. If the "
                                "transformer learns from its input, fit it on the training "
                                "partition and then transform the test partition."
                            ),
                        })
                is_fit_transform = isinstance(function, ast.Attribute) and function.attr == "fit_transform"
            else:
                is_fit_transform = False
            for target in node.targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                        assignments.pop(name.id, None)
                if isinstance(target, ast.Name) and is_fit_transform:
                    assignments[target.id] = {"cell": number, "line": node.lineno}

    return {"findings": findings, "unparsed_code_cells": skipped_cells}


def classification_metrics(actual, predicted):
    totals = Counter(actual)
    correct = Counter(label for label, guess in zip(actual, predicted, strict=True) if label == guess)
    recall = {label: correct[label] / count for label, count in sorted(totals.items())}
    return {
        "accuracy": sum(correct.values()) / len(actual),
        "balanced_accuracy": sum(recall.values()) / len(recall),
        "recall_by_class": recall,
    }


def audit_csv(path, target, split, prediction=None):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return inspect_csv(stream, target, split, prediction)


def inspect_csv(stream, target, split, prediction=None, *, detailed=False):
    columns = [target, split]
    if prediction is not None:
        columns.append(prediction)
    if len(set(columns)) != len(columns):
        raise ValueError("Target, split, and prediction need distinct column names.")

    partitions = {"train": [], "test": []}
    reader = csv.DictReader(stream, strict=True)
    header = reader.fieldnames or []
    if any(not name.strip() for name in header):
        raise ValueError("Name every CSV column before auditing.")
    if len(set(header)) != len(header):
        raise ValueError("CSV column names must be unique.")
    if missing := set(columns) - set(header):
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    features = [column for column in header if column not in columns]
    if not features:
        raise ValueError("At least one feature column is required.")
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Wrong number of values on CSV line {reader.line_num}.")
        partition = row[split].strip().lower()
        if partition not in partitions:
            raise ValueError(f"Expected train or test on CSV line {reader.line_num}.")
        if not row[target].strip():
            raise ValueError(f"Missing target on CSV line {reader.line_num}.")
        if prediction is not None and partition == "test" and not row[prediction].strip():
            raise ValueError(f"Missing test prediction on CSV line {reader.line_num}.")
        partitions[partition].append(row)

    train = partitions["train"]
    test = partitions["test"]
    if not train or not test:
        raise ValueError("Provide at least one train row and one test row.")

    train_features = {tuple(row[column] for column in features) for row in train}
    duplicate_test_rows = sum(tuple(row[column] for column in features) in train_features for row in test)
    training_labels = Counter(row[target] for row in train)
    # Resolve ties consistently without looking at the test partition.
    majority = min(training_labels, key=lambda label: (-training_labels[label], label))
    actual = [row[target] for row in test]
    result = {
        "train_rows": len(train),
        "test_rows": len(test),
        "test_rows_with_train_feature_match": duplicate_test_rows,
        "feature_match_columns": features,
        "test_class_counts": dict(sorted(Counter(actual).items())),
        "majority_baseline": {
            "prediction": majority,
            **classification_metrics(actual, [majority] * len(test)),
        },
    }
    if prediction is not None:
        guesses = [row[prediction] for row in test]
        result["supplied_predictions"] = classification_metrics(actual, guesses)
        if detailed:
            result["evaluation"] = evaluate_classes(actual, guesses)
    return result


def evaluate_classes(actual, guesses):
    # Keep the original command-line audit usable with just the standard library.
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    labels = sorted(set(actual) | set(guesses))
    if len(labels) > 100:
        raise ValueError("Choose classification labels with up to 100 classes. Check for IDs or probabilities.")
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, guesses, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(actual, guesses, labels=labels)
    classes = []
    for i, label in enumerate(labels):
        classes.append({
            "label": label,
            "precision": float(precision[i]) if matrix[:, i].sum() else None,
            "recall": float(recall[i]) if support[i] else None,
            "f1": float(f1[i]),
            "support": int(support[i]),
        })
    return {"classes": classes, "labels": labels, "matrix": matrix.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--prediction")
    args = parser.parse_args()
    try:
        report = {
            "notebook": audit_notebook(args.notebook),
            "dataset": audit_csv(args.csv, args.target, args.split, args.prediction),
        }
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

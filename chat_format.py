"""Presentation rules shared by new replies and previously saved chat turns."""
import ast
import io
import re
import textwrap
import tokenize

_FENCE = re.compile(r"```([^\n`]*)(?:\n(.*?))?```", re.S)
_INLINE = re.compile(r"(?<!`)`([^`]+)`(?!`)")
_CITATION = re.compile(r"[ \t]*\[(?:Evaluation[^\]\n]*|Notebook checks|Feature overlap|Audit)\]")
_TRAILER = re.compile(
    r"\n+\s*\*\*Audit note:\*\* Treat the score cautiously until the possible data "
    r"leakage and matching records have been reviewed\.\s*$", re.I)
_CAUTION = re.compile(
    r"leakage|before trusting this score|review the flagged issues|over[- \u2011]?optimistic|inflated|unreliable|misleading|memor[iy][sz]|"
    r"cannot be trusted|can['’]t trust|be careful|cautio|not (?:a )?(?:reliable|trustworthy)|"
    r"don['’]t (?:rely|trust)|wouldn['’]t trust|too good|not really", re.I)
_PREDICTION = re.compile(
    r"\b(?P<subject>(?:(?:the|your|its)\s+)?(?:(?:new|test|model['’]s|reported|balanced|final)\s+)*"
    r"(?:accuracy|score|performance))\s+(?:(?:is|will be)\s+(?:certain|guaranteed|likely|expected|going|bound)\s+to|"
    r"(?:will|must|should|shall)(?:\s+(?:definitely|likely|probably|always|certainly|inevitably))?)\s+"
    r"(?:drop|decline|decrease|fall|rise|improve|increase|go (?:up|down)|be (?:higher|lower))\b"
    r"(?:\s+(?:to|by)\s+\d+(?:\.\d+)?\s*%?)?", re.I)
_TRAIN_ONLY = re.compile(
    r"(?:fit|learn|train)\b[^.\n]{0,100}\b(?:only|just|exclusively)\b[^.\n]{0,50}\btrain(?:ing)?\b|"
    r"\bfit\b[^.\n]{0,95}\btraining\b[^.\n]{0,35}\bonly\b|"
    r"\.fit(?:_transform)?\(\s*X_train\b", re.I)


def python_lines(source):
    """Restore flattened assignments only if the repaired Python parses."""
    source = textwrap.dedent(source).strip("\n")
    if len(source) > 16000:
        return source
    try:
        tree = ast.parse(source)
        if len(tree.body) > 1 and "\n" not in source:
            return ast.unparse(tree)
        return source
    except (SyntaxError, ValueError, RecursionError):
        pass
    # Markdown can collapse line breaks into spaces. Ignore strings and call keywords.
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        lines = source.split("\n")
        depth = 0
        cuts = []
        for i, token in enumerate(tokens[:-1]):
            if token.type == tokenize.OP:
                if token.string in ("(", "[", "{"):
                    depth += 1
                elif token.string in (")", "]", "}"):
                    depth -= 1
            if (depth == 0 and i and token.type == tokenize.NAME and tokens[i+1].string == "="
                    and tokens[i-1].end[0] == token.start[0] and tokens[i-1].string != ","
                    and token.start[1] > tokens[i-1].end[1]):
                cuts.append(token.start)
        for row, col in reversed(cuts):
            line = lines[row-1]
            lines[row-1] = line[:col].rstrip() + "\n" + line[col:]
        repaired = "\n".join(lines)
        ast.parse(repaired)
        return repaired
    except (SyntaxError, ValueError, RecursionError, tokenize.TokenError):
        return source


def _promote(match):
    source = match[1].strip()
    if "=" not in source or len(source) > 16000:
        return match[0]
    normalized = python_lines(source)
    try:
        tree = ast.parse(normalized)
    except (SyntaxError, ValueError, RecursionError):
        return match[0]
    if len(tree.body) < 2 or not any(isinstance(n, ast.Assign) for n in tree.body):
        return match[0]
    return "\n\n```python\n" + normalized + "\n```\n\n"


def _prose(text):
    # Don't rewrite Python strings, small tokens or model variable names.
    parts, pos = [], 0
    def qualify(prose):
        return _PREDICTION.sub(lambda m: m["subject"] + " may change", prose)
    for inline in _INLINE.finditer(text):
        parts.extend([qualify(text[pos:inline.start()]), _promote(inline)])
        pos = inline.end()
    parts.append(qualify(text[pos:]))
    return "".join(parts)


def _markdown(text):
    """Isolate wide pipe tables so only their own widget needs to scroll."""
    text = _CITATION.sub("", text).strip()
    lines = text.splitlines()
    start, i = 0, 0
    while i + 1 < len(lines):
        rule = lines[i + 1].strip().strip("|").split("|")
        if ("|" in lines[i] and len(rule) >= 2
                and all(re.fullmatch(r":?-{3,}:?", col.strip()) for col in rule)):
            before = "\n".join(lines[start:i]).strip()
            if before:
                yield "markdown", before
            end = i + 2
            while end < len(lines) and "|" in lines[end]:
                end += 1
            yield "markdown", "\n".join(line.strip() for line in lines[i:end])
            start = i = end
        else:
            i += 1
    after = "\n".join(lines[start:]).strip()
    if after:
        yield "markdown", after


def format_answer(text):
    """Normalize provider formatting without changing strings inside Python blocks."""
    text = text.replace("\r\n", "\n")
    old = _TRAILER.search(text)
    if old:
        text = text[:old.start()].rstrip()
        if not _CAUTION.search(text):
            text = "Review the flagged issues before relying on this score.\n\n" + text
    legacy_rule = "**Verified rule:** Split first; fit preprocessing only on the training data and transform the test data using that fitted transformer."
    if text.endswith(legacy_rule) and _TRAIN_ONLY.search(text[:-len(legacy_rule)]):
        text = text[:-len(legacy_rule)].rstrip()
    parts, pos = [], 0
    for fence in _FENCE.finditer(text):
        parts.append(_prose(text[pos:fence.start()]))
        tag, body = fence[1].strip(), fence[2]
        if body is None:
            body = re.sub(r"^(?:python|py)\s+", "", tag, flags=re.I)
            tag = "python"
        if tag.lower() in {"", "py", "python", "python3"}:
            parts.append("```python\n" + python_lines(body) + "\n```")
        else:
            parts.append(fence[0])
        pos = fence.end()
    parts.append(_prose(text[pos:]))
    return "".join(parts).strip()


def finish_answer(text, report, *, scores=False, repair=False):
    data = report["dataset"]
    findings = report["notebook"]["findings"]
    overlap = data["test_rows_with_train_feature_match"]
    text = format_answer(text)
    if scores and (findings or overlap) and not _CAUTION.search(text):
        reasons = []
        if findings:
            reasons.append("the data preparation before the split")
        if overlap:
            reasons.append("the matching training and test records")
        text = "Before trusting this score, check " + " and ".join(reasons) + ".\n\n" + text
    if repair and findings and not _TRAIN_ONLY.search(text):
        text += ("\n\nSplit the data first. Fit preprocessing only on the training rows, "
                 "then use the same settings on the test rows.")
    return text


def blocks(text):
    """Yield separate Streamlit code widgets and Markdown, including complete tables."""
    text = format_answer(text)
    start = 0
    for fence in _FENCE.finditer(text):
        yield from _markdown(text[start:fence.start()])
        yield fence[1].strip().lower() or "python", (fence[2] or "").strip("\n")
        start = fence.end()
    yield from _markdown(text[start:])

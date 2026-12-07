"""Merge the metrics and docking CSVs of one target into a small HTML report.

Standard library only, so it can be unit-tested without rdkit/pandas/torch.

Input formats
-------------
metrics.csv (eval_ligands.py)
    Pocket Index, QED, SA, LogP, Lipinski, Diversity, Source File
    -> one row per molecule

qvina2_scores.csv (analysis/docking.py)
    index, receptor, ligand, scores
    -> one row per SDF file; `scores` is the repr of a Python list holding one
       score per molecule in that file, in file order.

The two are joined by molecule position. analysis/docking.py reads the SDF with
sanitize=False while eval_ligands.py drops molecules RDKit cannot parse, so the
counts can differ; when they do, the report says so instead of silently
mis-aligning the columns.
"""

from __future__ import annotations

import argparse
import ast
import csv
import html
import math
import os
from typing import Any, Dict, List, Optional, Sequence

METRIC_FIELDS = ("QED", "SA", "LogP", "Lipinski", "Diversity")


def read_metrics(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for i, row in enumerate(rows):
        rec: Dict[str, Any] = {"index": i}
        for field in METRIC_FIELDS:
            rec[field] = to_float(row.get(field))
        rec["source"] = row.get("Source File", "")
        out.append(rec)
    return out


def read_docking(path: Optional[str]) -> List[float]:
    """Flatten the per-file score lists into one list, in file order."""
    if not path or not os.path.exists(path):
        return []
    scores: List[float] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            raw = (row.get("scores") or "").strip()
            if not raw:
                continue
            try:
                parsed = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                continue
            if not isinstance(parsed, (list, tuple)):
                parsed = [parsed]
            for value in parsed:
                number = to_float(value)
                if number is not None:
                    scores.append(number)
    return scores


def to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def summarize(values: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [v for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    mean = sum(clean) / len(clean)
    var = sum((v - mean) ** 2 for v in clean) / len(clean)
    return {"n": len(clean), "mean": mean, "std": math.sqrt(var),
            "min": min(clean), "max": max(clean)}


def fmt(value: Optional[float], digits: int = 3) -> str:
    return "-" if value is None else ("%.*f" % (digits, value))


def build(target: str, metrics: List[Dict[str, Any]],
          scores: List[float], top_n: int = 10) -> Dict[str, Any]:
    aligned = len(scores) == len(metrics) and bool(metrics)
    rows = []
    for i, rec in enumerate(metrics):
        row = dict(rec)
        row["Vina"] = scores[i] if aligned else None
        rows.append(row)

    summary = {field: summarize([r[field] for r in rows])
               for field in METRIC_FIELDS}
    summary["Vina"] = summarize(scores if scores else [])

    if aligned:
        top = sorted([r for r in rows if r["Vina"] is not None],
                     key=lambda r: r["Vina"])[:top_n]
    else:
        top = sorted(rows, key=lambda r: (r["QED"] is None, -(r["QED"] or 0))
                     )[:top_n]

    return {"target": target, "rows": rows, "scores": scores,
            "summary": summary, "top": top, "aligned": aligned,
            "n_metrics": len(metrics), "n_scores": len(scores)}


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem;color:#222}
h1{font-size:1.4rem;margin-bottom:.2rem}
.sub{color:#666;font-size:.85rem;margin-bottom:1.5rem}
table{border-collapse:collapse;margin:0 0 2rem;font-size:.85rem}
th,td{border:1px solid #ddd;padding:.35rem .6rem;text-align:right}
th{background:#f5f5f5;text-align:left}
td:first-child,th:first-child{text-align:left}
.warn{background:#fff6e5;border-left:4px solid #e8a33d;padding:.7rem 1rem;
      margin:0 0 1.5rem;font-size:.85rem}
caption{text-align:left;font-weight:600;padding:.4rem 0}
"""


def render_html(data: Dict[str, Any]) -> str:
    target = html.escape(data["target"])
    parts = ["<!DOCTYPE html>", "<html><head><meta charset='utf-8'>",
             "<title>SphericalDiff - %s</title>" % target,
             "<style>%s</style></head><body>" % CSS,
             "<h1>SphericalDiff report: %s</h1>" % target,
             "<p class='sub'>%d molecule(s) evaluated, %d docking score(s)</p>"
             % (data["n_metrics"], data["n_scores"])]

    if not data["aligned"] and data["n_scores"]:
        parts.append(
            "<p class='warn'><b>Not joined.</b> eval_ligands.py reported %d "
            "molecule(s) but docking returned %d score(s), so per-molecule "
            "rows cannot be matched reliably. The summary below reports each "
            "source separately.</p>" % (data["n_metrics"], data["n_scores"]))

    parts.append("<table><caption>Summary</caption><tr><th>Property</th>"
                 "<th>n</th><th>mean</th><th>std</th><th>min</th>"
                 "<th>max</th></tr>")
    for name in list(METRIC_FIELDS) + ["Vina"]:
        s = data["summary"][name]
        parts.append("<tr><th>%s</th><td>%d</td><td>%s</td><td>%s</td>"
                     "<td>%s</td><td>%s</td></tr>"
                     % (name, s["n"], fmt(s["mean"]), fmt(s["std"]),
                        fmt(s["min"]), fmt(s["max"])))
    parts.append("</table>")

    label = ("Top %d by Vina score" if data["aligned"] else "Top %d by QED")
    parts.append("<table><caption>%s</caption><tr><th>#</th>"
                 "<th>Vina</th><th>QED</th><th>SA</th><th>LogP</th>"
                 "<th>Lipinski</th></tr>" % (label % len(data["top"])))
    for row in data["top"]:
        parts.append("<tr><td>%d</td><td>%s</td><td>%s</td><td>%s</td>"
                     "<td>%s</td><td>%s</td></tr>"
                     % (row["index"], fmt(row.get("Vina"), 2), fmt(row["QED"]),
                        fmt(row["SA"]), fmt(row["LogP"]),
                        fmt(row["Lipinski"], 0)))
    parts.append("</table></body></html>")
    return "\n".join(parts)


def write_csv(path: str, data: Dict[str, Any]) -> None:
    fields = ["target", "molecule", "Vina"] + list(METRIC_FIELDS) + ["source"]
    ensure_parent(path)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in data["rows"]:
            writer.writerow({"target": data["target"], "molecule": row["index"],
                             "Vina": row.get("Vina"), "source": row["source"],
                             **{f: row[f] for f in METRIC_FIELDS}})


def ensure_parent(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--docking", default=None)
    parser.add_argument("--out-html", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args(argv)

    data = build(args.target, read_metrics(args.metrics),
                 read_docking(args.docking), top_n=args.top_n)

    ensure_parent(args.out_html)
    with open(args.out_html, "w", encoding="utf-8") as handle:
        handle.write(render_html(data))
    write_csv(args.out_csv, data)

    print("%s: %d molecule(s), %d score(s), joined=%s -> %s"
          % (args.target, data["n_metrics"], data["n_scores"],
             data["aligned"], args.out_html))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

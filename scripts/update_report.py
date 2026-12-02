"""Inject the measured tables from a benchmark run into docs/report.md.

Keeps the report honest: the tables cannot drift from the runs, because
they are written by the run.

    python scripts/update_report.py --results outputs/benchmark_real/results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

MARK = "<!--RESULTS-->"


def md_table(rows):
    head = ("| method | MAE | MSE | RMSE | NAE | regions/frame | ms/frame | FPS |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|\n")
    return head + "".join(
        f"| {r['name']} | {r['mae']:.2f} | {r['mse']:.1f} | {r['rmse']:.2f} "
        f"| {r['nae']:.3f} | {r['mean_regions']:.0f} | {r['ms_per_frame']:.1f} "
        f"| {r['fps']:.1f} |\n" for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/benchmark_real/results.json")
    ap.add_argument("--report", default="docs/report.md")
    args = ap.parse_args()

    with open(args.results, encoding="utf-8") as fh:
        res = json.load(fh)
    env = res["env"]

    block = [MARK, "",
             "### Setup", "",
             "```", json.dumps(env, indent=2), "```", "",
             "### Baselines", "", md_table(res["baselines"])]
    if res.get("ablations"):
        block += ["### Ablations", "", md_table(res["ablations"])]
    text = "\n".join(block)

    with open(args.report, encoding="utf-8") as fh:
        report = fh.read()
    if MARK not in report:
        print(f"marker {MARK} not found in {args.report}")
        return 2
    start = report.index(MARK)
    end = report.index("## 5.", start)
    report = report[:start] + text + "\n" + report[end:]
    with open(args.report, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"{args.report} updated from {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

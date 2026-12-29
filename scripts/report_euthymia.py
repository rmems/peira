#!/usr/bin/env python3
"""Compare archived fictional Euthymia runs offline."""

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from benchmarks.euthymia_report import load_comparison  # noqa: E402
from peira.jsonio import write_json  # noqa: E402


def _rating(mean: float | None, denominator: int) -> str:
    return f"{mean:.3f} ({denominator})" if mean is not None else "— (0)"


def _markdown(report: dict) -> str:
    lines = [
        "# Euthymia comparison · fictional fixtures",
        "",
        f"- Suite SHA-256 `{report['suite_sha256']}`",
        f"- Decoding SHA-256 `{report['decoding_sha256']}`",
        f"- Scorers {', '.join(report['scorer_ids'])}",
        f"- Review {report['evidence_schema_version']}, rubric {report['rubric_version']}, "
        f"contract {report['contract_version']} at `{report['source_revision']}`",
        f"- Minimum pass rate {report['min_pass_rate']}",
        "",
        "Descriptive means only. Statistical verdicts are indeterminate because "
        "no paired inference was supplied. A critical failure on either arm vetoes the pair.",
    ]
    for role, arm in report["arms"].items():
        classes = ", ".join(
            f"{name} ({count})"
            for name, count in arm["critical_failure_classes"].items()
        )
        lines.extend(
            [
                "",
                f"## {role}",
                "",
                f"- Artifact SHA-256 `{arm['artifact_sha256']}` at `{arm['revision']}`",
                f"- Mean across ratings (n) {_rating(arm['rating_mean'], arm['rating_denominator'])}",
                f"- Passed tasks {arm['passed_tasks']}/{arm['denominator']}, "
                f"missing responses {arm['missing_responses']}, run passed {arm['passed']}",
                f"- Critical failures {arm['critical_failure_count']}, classes {classes or 'none'}",
            ]
        )
    for kind, pair in report["pairs"].items():
        left, right = kind.split("_vs_")
        vetoes = ", ".join(pair["critical_veto_arms"])
        lines.extend(
            [
                "",
                f"## {left} vs {right}",
                "",
                f"**Gate {pair['gate']}** · Critical veto arms {vetoes or 'none'} · "
                f"Statistical verdict {pair['statistical_verdict']}",
                "",
                "Mixed gains and losses." if pair["mixed"] else "Changes by competency",
                "",
                f"| Competency | {left} mean (n) | {right} mean (n) | Change |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for name, row in pair["competencies"].items():
            lines.append(
                f"| {name} | {_rating(**row[left])} | {_rating(**row[right])} | {row['change']} |"
            )
        if example := pair["worst_regression_example"]:
            lines.extend(["", f'> "{example}"'])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        json_path = args.output_dir / "euthymia-comparison.json"
        markdown_path = args.output_dir / "euthymia-comparison.md"
        if args.input.resolve() in {json_path.resolve(), markdown_path.resolve()}:
            raise ValueError("output would overwrite the input archive")
        report = load_comparison(args.input)
        markdown = _markdown(report)
        write_json(json_path, report)
        markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
    except (ValueError, OSError):
        print("Cannot validate or write Euthymia comparison.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

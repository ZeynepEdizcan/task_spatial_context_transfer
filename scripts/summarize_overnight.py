#!/usr/bin/env python3
"""Generate a concise Markdown summary of an overnight OpenProblems workstation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import yaml


def summarize_stage(stage_dir: Path) -> list[str]:
    lines: list[str] = []
    score_file = stage_dir / "results" / "score_uns.yaml"
    runs_file = stage_dir / "results" / "runs.yaml"
    qc_file = stage_dir / "report" / "quality_control.json"

    if runs_file.exists():
        runs = yaml.safe_load(runs_file.read_text()) or []
        succ = sum(1 for r in runs if r.get("status") == "succeeded")
        fail = [r for r in runs if r.get("status") != "succeeded"]
        lines.append(f"- **Component runs**: `{succ}/{len(runs)}` succeeded")
        for r in fail[:10]:
            err = (r.get("error") or "").strip().splitlines()
            tail = err[-1] if err else "unknown error"
            lines.append(f"  - FAILED `{r.get('run_id')}` (exit `{r.get('exit_code')}`): `{tail}`")

    if qc_file.exists():
        qc = json.loads(qc_file.read_text())
        nz = [x for x in qc if x.get("severity_value", 0) > 0]
        lines.append(f"- **OpenProblems QC checks**: `{len(qc) - len(nz)}/{len(qc)}` severity 0")
        for x in nz[:8]:
            lines.append(f"  - `[sev={x.get('severity_value')}]` {x.get('category')}: {x.get('label')}")

    if score_file.exists():
        scores = yaml.safe_load(score_file.read_text()) or []
        by_ds: dict[str, dict[str, dict[str, float]]] = {}
        for entry in scores:
            ds = str(entry.get("dataset_id", "?"))
            method = str(entry.get("method_id", "?"))
            m_ids = entry.get("metric_ids") or []
            m_vals = entry.get("metric_values") or []
            for mid, mval in zip(m_ids, m_vals):
                by_ds.setdefault(ds, {}).setdefault(method, {})[str(mid)] = float(mval)

        for ds, methods in sorted(by_ds.items()):
            lines.append(f"\n#### `{ds}`\n")
            lines.append("| Method | Energy Distance (↓) | RMSE (↓) | Pearson Δ (↑) |")
            lines.append("| :--- | ---: | ---: | ---: |")
            for method, mdict in sorted(methods.items()):
                ed = f"{mdict['energy_distance']:.5f}" if "energy_distance" in mdict else "—"
                rmse_val = f"{mdict['rmse']:.5f}" if "rmse" in mdict else "—"
                pd_val = f"{mdict['pearson_delta']:.5f}" if "pearson_delta" in mdict else "—"
                lines.append(f"| `{method}` | {ed} | {rmse_val} | {pd_val} |")

    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()

    out_root: Path = args.out_root
    manifest_file = out_root / "run_manifest.json"
    status_file = out_root / "stage_status.tsv"

    md: list[str] = ["# OpenProblems Overnight Verification Summary\n"]
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        md.append("## Run Provenance\n")
        for k, v in manifest.items():
            md.append(f"- **{k}**: `{v}`")
        md.append("")

    if status_file.exists():
        md.append("## Stage Status\n")
        md.append("| Stage | Status | Duration (s) |")
        md.append("| :--- | :--- | ---: |")
        for raw in status_file.read_text().splitlines():
            parts = raw.split("\t")
            if len(parts) >= 3:
                md.append(f"| `{parts[0]}` | **{parts[1]}** | {parts[2]} |")
        md.append("")

    for stage_dir in sorted(p for p in out_root.iterdir() if p.is_dir() and p.name.startswith("stage")):
        md.append(f"## {stage_dir.name}\n")
        stage_lines = summarize_stage(stage_dir)
        if stage_lines:
            md.extend(stage_lines)
        else:
            md.append("- *(No score outputs recorded in this directory; see logs.)*")
        md.append("")

    (out_root / "MORNING_SUMMARY.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()

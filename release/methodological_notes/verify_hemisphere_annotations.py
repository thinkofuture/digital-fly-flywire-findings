#!/usr/bin/env python3
"""Read-only verification of upstream DNa02, P9 (DNp09), and sensory group hemisphere labels
against official FlyWire annotation releases v2.1.0 and v3.1.0.

Usage:
    ~/miniforge3/envs/fly-brain-mac/bin/python release/methodological_notes/verify_hemisphere_annotations.py
    ~/miniforge3/envs/fly-brain-mac/bin/python release/methodological_notes/verify_hemisphere_annotations.py --json

Strict Guarantees:
    - Strictly read-only over `code/` and `data/annotations/`.
    - Prints exact TSV line numbers, root_ids, soma (x, y, z) coordinates,
      neurotransmitter predictions/annotations, and v2.1.0 vs v3.1.0 consistency.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
NB_PATH = ROOT / "code" / "paper-phil-drosophila" / "example.ipynb"
BENCH_PATH = ROOT / "code" / "benchmark.py"
V2_TSV = ROOT / "data" / "annotations" / "v2.1.0" / "Supplemental_file1_neuron_annotations.tsv"
V3_TSV = ROOT / "data" / "annotations" / "v3.1.0" / "Supplemental_file1_neuron_annotations.tsv"
MANIFEST_PATH = ROOT / "data" / "annotations" / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_upstream_sources() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    bench_lines = BENCH_PATH.read_text(encoding="utf-8").splitlines()

    # 1. Named left/right singletons in example.ipynb Cell 3
    cell3_lines = "".join(nb["cells"][3]["source"]).splitlines()
    singletons: list[dict[str, Any]] = []
    for idx, line in enumerate(cell3_lines, 1):
        m = re.match(r"^([A-Za-z0-9_]+)\s*=\s*(7205759406\d+)", line.strip())
        if m:
            var_name, rid_str = m.group(1), m.group(2)
            claimed = "left" if var_name.endswith("_left") else ("right" if var_name.endswith("_right") else "unspecified")
            singletons.append(
                {
                    "upstream_name": var_name,
                    "root_id": int(rid_str),
                    "claimed_side": claimed,
                    "source_location": f"code/paper-phil-drosophila/example.ipynb Cell 3 line {idx}",
                }
            )

    # Also cross-reference benchmark.py P9 comments (lines 91-94)
    bench_p9: dict[int, str] = {}
    for lineno, line in enumerate(bench_lines, 1):
        if "P9 left" in line or "P9 right" in line:
            m_id = re.search(r"(7205759406\d+)", line)
            if m_id:
                bench_p9[int(m_id.group(1))] = f"code/benchmark.py:{lineno} ({line.strip()})"
    for rec in singletons:
        if rec["root_id"] in bench_p9:
            rec["benchmark_location"] = bench_p9[rec["root_id"]]

    # 2. Sensory/stimulus groups in example.ipynb and benchmark.py
    def extract_ids(cell_idx: int) -> list[int]:
        return [int(x) for x in re.findall(r"7205759406\d+", "".join(nb["cells"][cell_idx]["source"]))]

    bench_txt = "\n".join(bench_lines)
    m_sugar = re.search(r"'sugar':.*?'neu_exc':\s*\[(.*?)\]", bench_txt, re.S)
    sugar_bench_ids = [int(x) for x in re.findall(r"7205759406\d+", m_sugar.group(1))] if m_sugar else []

    groups = {
        "all_JOs (example.ipynb Cell 27; heading '#Bilateral JO-CE')": {
            "source": "code/paper-phil-drosophila/example.ipynb Cell 25 & Cell 27",
            "ids": extract_ids(27),
        },
        "sugar_GRNs (example.ipynb Cell 10)": {
            "source": "code/paper-phil-drosophila/example.ipynb Cell 10",
            "ids": extract_ids(10),
        },
        "sugar (code/benchmark.py:61-83)": {
            "source": "code/benchmark.py:61-83",
            "ids": sugar_bench_ids,
        },
        "bitter_GRNs (example.ipynb Cell 15)": {
            "source": "code/paper-phil-drosophila/example.ipynb Cell 15",
            "ids": extract_ids(15),
        },
        "LC_4s (example.ipynb Cell 21)": {
            "source": "code/paper-phil-drosophila/example.ipynb Cell 21",
            "ids": extract_ids(21),
        },
        "Or56a (example.ipynb Cell 34)": {
            "source": "code/paper-phil-drosophila/example.ipynb Cell 34",
            "ids": extract_ids(34),
        },
    }
    return singletons, groups


def scan_tsv(path: Path, target_ids: set[int], collect_global_soma: bool = False) -> tuple[dict[int, dict[str, Any]], dict[str, list[float]]]:
    found: dict[int, dict[str, Any]] = {}
    soma_by_side: dict[str, list[float]] = {"left": [], "right": [], "center": []}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for lineno, row in enumerate(reader, start=2):
            rid = int(row["root_id"])
            if rid in target_ids:
                row["_lineno"] = lineno
                found[rid] = row
            if collect_global_soma:
                side = row.get("side", "")
                sx = row.get("soma_x", "")
                if side in soma_by_side and sx:
                    soma_by_side[side].append(float(sx))
    return found, soma_by_side


def fmt_soma(row: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    vals = []
    for k in ("soma_x", "soma_y", "soma_z"):
        v = row.get(k, "")
        vals.append(int(round(float(v))) if v else None)
    return tuple(vals)  # type: ignore[return-value]


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify upstream FlyWire hemisphere labels against v2.1.0 and v3.1.0.")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON instead of Markdown tables.")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    v2_sha = sha256_file(V2_TSV)
    v3_sha = sha256_file(V3_TSV)
    assert v2_sha == manifest["versions"]["v2.1.0"]["sha256"], "v2.1.0 TSV SHA256 mismatch!"
    assert v3_sha == manifest["versions"]["v3.1.0"]["sha256"], "v3.1.0 TSV SHA256 mismatch!"

    singletons, groups = parse_upstream_sources()
    all_ids = {s["root_id"] for s in singletons}
    for g in groups.values():
        all_ids.update(g["ids"])

    v2_map, _ = scan_tsv(V2_TSV, all_ids, collect_global_soma=False)
    v3_map, soma_by_side = scan_tsv(V3_TSV, all_ids, collect_global_soma=True)

    # Summarize singletons
    singleton_rows = []
    for s in singletons:
        rid = s["root_id"]
        r2 = v2_map[rid]
        r3 = v3_map[rid]
        soma2 = fmt_soma(r2)
        soma3 = fmt_soma(r3)
        side_match_versions = r2["side"] == r3["side"]
        soma_match_versions = soma2 == soma3
        status = "MATCH" if s["claimed_side"] == r3["side"] else "INVERTED"
        singleton_rows.append(
            {
                "upstream_name": s["upstream_name"],
                "root_id": rid,
                "claimed_side": s["claimed_side"],
                "v2_line": r2["_lineno"],
                "v2_side": r2["side"],
                "v2_cell_type": r2.get("cell_type") or "",
                "v2_hemibrain_type": r2.get("hemibrain_type") or "",
                "v3_line": r3["_lineno"],
                "v3_side": r3["side"],
                "v3_cell_type": r3.get("cell_type") or "",
                "v3_hemibrain_type": r3.get("hemibrain_type") or "",
                "soma_xyz": list(soma3),
                "top_nt": r3.get("top_nt") or "",
                "top_nt_conf": round(float(r3["top_nt_conf"]), 4) if r3.get("top_nt_conf") else None,
                "v2_known_nt": r2.get("known_nt") or "",
                "v3_known_nt": r3.get("known_nt") or "",
                "v2_v3_side_and_soma_identical": side_match_versions and soma_match_versions,
                "status": status,
                "source_location": s["source_location"],
                "benchmark_location": s.get("benchmark_location", ""),
            }
        )

    # Summarize groups
    group_rows = []
    for gname, ginfo in groups.items():
        ids = ginfo["ids"]
        c2 = dict(Counter(v2_map[i]["side"] for i in ids))
        c3 = dict(Counter(v3_map[i]["side"] for i in ids))
        group_rows.append(
            {
                "group": gname,
                "source": ginfo["source"],
                "count": len(ids),
                "unique_count": len(set(ids)),
                "v2_side_counts": c2,
                "v3_side_counts": c3,
                "v2_v3_identical": c2 == c3,
            }
        )

    # Global soma_x midline summary from v3.1.0
    midline_summary = {}
    for side, xs in soma_by_side.items():
        xs_sorted = sorted(xs)
        n = len(xs_sorted)
        midline_summary[side] = {
            "n_with_soma": n,
            "min": int(round(xs_sorted[0])),
            "p05": int(round(xs_sorted[int(0.05 * (n - 1))])),
            "median": int(round(statistics.median(xs_sorted))),
            "p95": int(round(xs_sorted[int(0.95 * (n - 1))])),
            "max": int(round(xs_sorted[-1])),
        }

    report = {
        "annotations_sha256_verified": True,
        "v2_1_0_sha256": v2_sha,
        "v3_1_0_sha256": v3_sha,
        "all_singletons_v2_v3_side_and_soma_identical": all(r["v2_v3_side_and_soma_identical"] for r in singleton_rows),
        "inverted_singletons": [r["upstream_name"] for r in singleton_rows if r["status"] == "INVERTED"],
        "matching_singletons": [r["upstream_name"] for r in singleton_rows if r["status"] == "MATCH"],
        "global_v3_soma_x_by_side": midline_summary,
        "singletons": singleton_rows,
        "stimulus_groups": group_rows,
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("# FlyWire Hemisphere Annotation Verification (v2.1.0 vs v3.1.0)\n")
    print(f"- **v2.1.0 TSV SHA256**: `{v2_sha}` (verified against `data/annotations/manifest.json`)")
    print(f"- **v3.1.0 TSV SHA256**: `{v3_sha}` (verified against `data/annotations/manifest.json`)")
    print(f"- **All 12 named neurons identical in `side` & `soma_(x,y,z)` between v2.1.0 and v3.1.0**: `{report['all_singletons_v2_v3_side_and_soma_identical']}`")
    print(f"- **Global v3.1.0 anatomical midline (`soma_x`)**: `left` median={midline_summary['left']['median']} (p05–p95: {midline_summary['left']['p05']}–{midline_summary['left']['p95']}), `center` median={midline_summary['center']['median']}, `right` median={midline_summary['right']['median']} (p05–p95: {midline_summary['right']['p05']}–{midline_summary['right']['p95']})\n")

    print("## 1. Named Left/Right Neurons in Upstream `example.ipynb` Cell 3 (& `benchmark.py`)\n")
    print("| Upstream Name | FlyWire `root_id` | Upstream Claim | Official `side` (v2.1.0 / v3.1.0) | Status | v2.1.0 Line | v3.1.0 Line | v3 `cell_type` (v2 `hemibrain_type`) | `soma_(x, y, z)` | `top_nt` (conf) / v3 `known_nt` |")
    print("|---|---|---|:---:|:---:|---:|---:|---|---|---|")
    for r in singleton_rows:
        sx, sy, sz = r["soma_xyz"]
        ctype = f"{r['v3_cell_type']} ({r['v2_hemibrain_type']})" if r["v2_hemibrain_type"] else r["v3_cell_type"]
        nt = f"{r['top_nt']} ({r['top_nt_conf']}) / {r['v3_known_nt'] or '—'}"
        print(
            f"| `{r['upstream_name']}` | `{r['root_id']}` | {r['claimed_side']} | "
            f"**{r['v2_side']} / {r['v3_side']}** | **{r['status']}** | "
            f"L{r['v2_line']} | L{r['v3_line']} | `{ctype}` | `({sx}, {sy}, {sz})` | {nt} |"
        )

    print("\n## 2. Sensory / Stimulus Groups Hemisphere Composition\n")
    print("| Group | Count | v2.1.0 `side` Counts | v3.1.0 `side` Counts | v2 == v3 |")
    print("|---|---:|---|---|:---:|")
    for g in group_rows:
        print(
            f"| {g['group']} | {g['count']} | `{json.dumps(g['v2_side_counts'])}` | "
            f"`{json.dumps(g['v3_side_counts'])}` | {'YES' if g['v2_v3_identical'] else 'NO'} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

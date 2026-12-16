"""Compare versioned annotations for the neurons used by Experiments 2 and 3."""

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd


root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "code"))

from annotation_loader import load_annotations, annotation_path


audit_fields = ["side", "cell_type", "subclass", "known_nt"]
output_root = root / "data" / "annotations"
audit_ids = {}


def add_id(root_id, source):
    try:
        numeric_id = int(root_id)
    except (TypeError, ValueError):
        return
    if numeric_id < 10**17:
        return
    audit_ids.setdefault(numeric_id, set()).add(source)


def add_ids_from_text(path, source):
    text = path.read_text()
    for match in re.findall(r"\b720575940\d{9,}\b", text):
        add_id(match, source)


def add_ids_from_json(path, keys, source):
    payload = json.loads(path.read_text())

    def visit(value):
        if isinstance(value, dict):
            for key, nested_value in value.items():
                if key in keys:
                    if isinstance(nested_value, list):
                        for item in nested_value:
                            add_id(item, source)
                    else:
                        add_id(nested_value, source)
                visit(nested_value)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(payload)


def add_ids_from_csv(path, column, source):
    frame = pd.read_csv(path, dtype={column: str})
    for value in frame[column].dropna():
        add_id(value, source)


def collect_audit_ids():
    add_ids_from_text(
        root / "code" / "benchmark.py",
        "code/benchmark.py hardcoded Experiment 2/3 inputs",
    )
    add_ids_from_text(
        root / "experiments" / "decision_flip_test.py",
        "experiments/decision_flip_test.py hardcoded DNa02 readouts",
    )
    add_ids_from_csv(
        root / "experiments" / "results" / "exp2" / "selected_neurons.csv",
        "flywire_id",
        "Experiment 2 selected neurons",
    )
    add_ids_from_csv(
        root / "experiments" / "results" / "exp3" / "selected_neurons.csv",
        "flywire_id",
        "Experiment 3 selected neurons",
    )
    add_ids_from_json(
        root / "experiments" / "results" / "exp3" / "protocol.json",
        ["left_flywire_id", "right_flywire_id"],
        "Experiment 3 DNa02 readouts",
    )
    add_ids_from_json(
        root / "experiments" / "results" / "exp3" / "frozen_design.json",
        ["p9_ids", "sensory_ids"],
        "Experiment 3 frozen input",
    )
    pilot_root = root / "experiments" / "results" / "exp3" / "pilots"
    for path in sorted(pilot_root.glob("*/input.json")):
        add_ids_from_json(
            path,
            ["p9_ids", "sensory_ids"],
            f"Experiment 3 pilot {path.parent.name}",
        )


def normalize_value(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def file_digest(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def make_annotation_table(old_annotations, new_annotations):
    rows = []
    for root_id in sorted(audit_ids):
        row = {
            "root_id": root_id,
            "sources": "; ".join(sorted(audit_ids[root_id])),
        }
        for version, annotations in [
            ("v2.1.0", old_annotations),
            ("v3.1.0", new_annotations),
        ]:
            matches = annotations.loc[annotations["root_id"] == root_id]
            if len(matches) > 1:
                raise ValueError(f"Duplicate root_id {root_id} in {version}")
            for field in audit_fields:
                value = normalize_value(matches.iloc[0][field]) if len(matches) else ""
                row[f"{version}_{field}"] = value
        for field in audit_fields:
            row[f"{field}_changed"] = (
                row[f"v2.1.0_{field}"] != row[f"v3.1.0_{field}"]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_summary(annotation, completeness_ids, version):
    annotation_ids = set(annotation["root_id"].astype("int64"))
    covered_ids = annotation_ids.intersection(completeness_ids)
    return {
        "version": version,
        "annotation_rows": len(annotation),
        "unique_root_ids": int(annotation["root_id"].nunique()),
        "v783_neuron_count": len(completeness_ids),
        "v783_ids_covered": len(covered_ids),
        "v783_ids_missing": len(completeness_ids - annotation_ids),
        "annotation_ids_outside_v783": len(annotation_ids - completeness_ids),
        "v783_coverage_fraction": len(covered_ids) / len(completeness_ids),
        "nonempty": {
            field: int(annotation[field].notna().sum())
            for field in ["side", "cell_type", "cell_sub_class", "known_nt"]
        },
    }


def main():
    collect_audit_ids()
    old_annotations = load_annotations("v2.1.0")
    new_annotations = load_annotations("v3.1.0")
    annotation_table = make_annotation_table(old_annotations, new_annotations)
    changed_table = annotation_table[
        annotation_table[[f"{field}_changed" for field in audit_fields]].any(axis=1)
    ]

    completeness = pd.read_csv(
        root / "data" / "2025_Completeness_783.csv",
        index_col=0,
    )
    completeness_ids = set(completeness.index.astype("int64"))
    old_coverage = coverage_summary(old_annotations, completeness_ids, "v2.1.0")
    new_coverage = coverage_summary(new_annotations, completeness_ids, "v3.1.0")

    field_changes = {
        field: int(annotation_table[f"{field}_changed"].sum())
        for field in audit_fields
    }
    audit_coverage = {
        "audit_neuron_count": len(annotation_table),
        "v2.1.0_ids_found": int(
            annotation_table["root_id"].isin(set(old_annotations["root_id"])).sum()
        ),
        "v3.1.0_ids_found": int(
            annotation_table["root_id"].isin(set(new_annotations["root_id"])).sum()
        ),
        "ids_missing_from_v2.1.0": int(
            (~annotation_table["root_id"].isin(set(old_annotations["root_id"]))).sum()
        ),
        "ids_missing_from_v3.1.0": int(
            (~annotation_table["root_id"].isin(set(new_annotations["root_id"]))).sum()
        ),
    }

    special_ids = {
        "DNa02_left": 720575940629327659,
        "DNa02_right": 720575940604737708,
        "P9_DNp09_right": 720575940627652358,
        "P9_DNp09_left": 720575940635872101,
    }
    special_rows = []
    for name, root_id in special_ids.items():
        match = annotation_table.loc[annotation_table["root_id"] == root_id]
        if len(match) != 1:
            raise ValueError(f"Special neuron {name} is absent from audit table")
        special_row = {
            key: value.item() if hasattr(value, "item") else value
            for key, value in match.iloc[0].to_dict().items()
        }
        special_rows.append({"name": name, **special_row})

    diff_path = output_root / "exp2_exp3_annotation_diff.csv"
    changed_diff_path = output_root / "exp2_exp3_annotation_changes.csv"
    summary_path = output_root / "exp2_exp3_annotation_diff.json"
    annotation_table.to_csv(diff_path, index=False)
    changed_table.to_csv(changed_diff_path, index=False)
    summary = {
        "source": {
            "repository": "flyconnectome/flywire_annotations",
            "v2.1.0_tag_commit": "ebd66db2596fcc39c6950fb54ea3efa00f7fe8a0",
            "v3.1.0_tag_commit": "8587524c1748ce5ef2080822a2fc890fc03bf597",
        },
        "versions": {
            "v2.1.0": {
                "path": str(annotation_path("v2.1.0").relative_to(root)),
                **file_digest(annotation_path("v2.1.0")),
                **old_coverage,
            },
            "v3.1.0": {
                "path": str(annotation_path("v3.1.0").relative_to(root)),
                **file_digest(annotation_path("v3.1.0")),
                **new_coverage,
            },
        },
        "audit_scope": {
            "description": "All formal Experiment 2/3 targets, inputs, readouts, hardcoded IDs, and recorded Experiment 3 pilot inputs.",
            "sources": sorted(
                {
                    source
                    for sources in audit_ids.values()
                    for source in sources
                }
            ),
            **audit_coverage,
        },
        "field_changes": field_changes,
        "side_changes": int(annotation_table["side_changed"].sum()),
        "changed_neurons": int(len(changed_table)),
        "special_neurons": special_rows,
        "diff_path": str(diff_path.relative_to(root)),
        "changed_diff_path": str(changed_diff_path.relative_to(root)),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Versioned FlyWire annotation loading.

The connectivity model remains tied to FlyWire v783.  An annotation version
is a separate metadata choice and must be selected explicitly for historical
reproduction.
"""

import os
from pathlib import Path

import pandas as pd


_repo_root = Path(__file__).resolve().parents[1]
_annotation_root = _repo_root / "data" / "annotations"
_version_file = _annotation_root / "annotation_version.env"
_supported_versions = {"v2.1.0", "v3.1.0"}
_annotation_filename = "Supplemental_file1_neuron_annotations.tsv"


def _configured_version():
    requested_version = os.environ.get("ANNOTATION_VERSION")
    if requested_version:
        return requested_version.strip()

    for line in _version_file.read_text().splitlines():
        line = line.strip()
        if line.startswith("ANNOTATION_VERSION="):
            return line.split("=", 1)[1].strip()

    return "v3.1.0"


def annotation_path(version=None):
    """Return the local path for an exact annotation version."""
    selected_version = (version or _configured_version()).strip()
    if selected_version not in _supported_versions:
        supported_versions = ", ".join(sorted(_supported_versions))
        raise ValueError(
            f"Unsupported annotation version {selected_version!r}; "
            f"choose one of: {supported_versions}"
        )

    path = _annotation_root / selected_version / _annotation_filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Annotation file for {selected_version} is missing: {path}"
        )
    return path


def load_annotations(version=None):
    """Load annotations and expose ``subclass`` as a stable field name."""
    selected_version = (version or _configured_version()).strip()
    frame = pd.read_csv(
        annotation_path(selected_version),
        sep="\t",
        dtype={"root_id": "int64"},
        low_memory=False,
    )
    required_columns = {"root_id", "side", "cell_type", "cell_sub_class", "known_nt"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Annotation {selected_version} is missing columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
    frame["subclass"] = frame["cell_sub_class"]
    frame.attrs["annotation_version"] = selected_version
    return frame

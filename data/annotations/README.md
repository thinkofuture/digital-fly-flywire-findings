# Versioned FlyWire annotation metadata

These files are metadata layers only. The model remains on FlyWire v783
connectivity and the existing neuron inclusion set.

- `v2.1.0/` is retained for historical Experiment 1–3 reproduction.
- `v3.1.0/` is the default for new annotation-aware experiments.
- `annotation_version.env` records the default as
  `ANNOTATION_VERSION=v3.1.0`.
- Set `ANNOTATION_VERSION=v2.1.0` for an explicit historical selection.
- `code/annotation_loader.py` rejects unsupported versions and never resolves
  an implicit `latest`.

Both TSV files are official
[`flyconnectome/flywire_annotations`](https://github.com/flyconnectome/flywire_annotations)
release files:

- [v2.1.0 release](https://github.com/flyconnectome/flywire_annotations/releases/tag/v2.1.0)
  — tag commit `ebd66db2596fcc39c6950fb54ea3efa00f7fe8a0`
- [v3.1.0 release](https://github.com/flyconnectome/flywire_annotations/releases/tag/v3.1.0)
  — tag commit `8587524c1748ce5ef2080822a2fc890fc03bf597`

The v3.1.0 release was downloaded from its tagged
`supplemental_files/Supplemental_file1_neuron_annotations.tsv` path. Hashes,
coverage, and the Experiment 2/3 diff are in
`exp2_exp3_annotation_diff.json`,
`exp2_exp3_annotation_changes.csv`, and
`exp2_exp3_annotation_diff.csv`.

`experiments/decision_flip_test.py` explicitly loads `v2.1.0`; its historical
result files and the original v2.1.0 TSV under `experiments/results/exp3/` are
left unchanged.

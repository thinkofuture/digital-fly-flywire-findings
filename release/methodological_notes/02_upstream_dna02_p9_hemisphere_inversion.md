# Methodological Note 02: Upstream Hemisphere Label Inversion for `DNa02`, `P9 (DNp09)` (and `DNa01`/`MN9`) and Unilateral Stimulus Lists in FlyWire Whole-Brain Example Code

> **中文概要**
> 在将 FlyWire v783 全脑模型用于左右转向决策读出（`DNa02` L/R）与非对称感觉/指令输入（`P9 / DNp09` L/R）实验（Exp 3–10b）前的官方注释核验中，我们发现上游代码 **`code/paper-phil-drosophila/example.ipynb`（Cell 3）** 以及 **`code/benchmark.py`（第 91–94 行）** 中存在系统性的 **左右半球标反错误**：
> 1. **`P9 (DNp09)` 左右完全标反**：上游标注为 `P9_left` 的 `720575940627652358` 在 FlyWire 官方注释中实为 **`right`**（`soma_x = 158,656`），标注为 `P9_right` 的 `720575940635872101` 实为 **`left`**（`soma_x = 106,056`）。
> 2. **`DNa02` 左右完全标反**：上游标注为 `DNa02_right` 的 `720575940629327659` 实为 **`left`**（`soma_x = 101,328`），标注为 `DNa02_left` 的 `720575940604737708` 实为 **`right`**（`soma_x = 163,432`）。
> 3. **顺带检出同单元格中 `DNa01` 与 `MN9` 亦为左右标反**（共 4 对 8 个神经元标反；`P9_oDN1` 与 `aDN1` 则左右正确）。
> 4. **刺激组单侧性核查**：上游 Cell 25 标题写为 `#Bilateral JO-CE` 的 `all_JOs` 列表实际 **209/209 全部位于 `left` 半球**（非双侧）；`sugar_GRNs` 列表在 `example.ipynb`（Cell 10）中 **23/23 全部位于 `left`**，在 `code/benchmark.py`（第 61–83 行）中 **21/21 全部位于 `left`**。
>
> 以上所有 `side` 标签与 `soma_(x, y, z)` 坐标在 FlyWire 官方 **`v2.1.0`** 与 **`v3.1.0`** 两个发布版本中 **100% 完全一致**，并被全脑 118,104 个带胞体坐标神经元的解剖中线（`soma_x` 标准中位数：`left = 77,736`，`center = 131,284`，`right = 183,856`；单位为 FlyWire FAFB v14.1 体素，`4 nm/voxel`）独立证实。本项目自 Exp 3 至 Exp 10b 全程强制采用 FlyWire 官方 `side` 映射，避免任何左右转向语义倒置。本文附带只读核验脚本 [`verify_hemisphere_annotations.py`](verify_hemisphere_annotations.py)，可一键复现全部对照表。

---

## 1. Upstream Sources Audited

1. **`code/paper-phil-drosophila/example.ipynb` (Cell 3, lines 1–20)** (derived from Shiu et al. *Nature* 2024 Drosophila whole-brain connectome model example):
   ```python
   P9_oDN1_left = 720575940626730883
   P9_oDN1_right = 720575940620300308
   P9_left = 720575940627652358          # <-- INVERTED (official FlyWire side: right)
   P9_right =720575940635872101          # <-- INVERTED (official FlyWire side: left)
   DNa01_right = 720575940627787609      # <-- INVERTED (official FlyWire side: left)
   DNa01_left = 720575940644438551       # <-- INVERTED (official FlyWire side: right)
   DNa02_right = 720575940629327659      # <-- INVERTED (official FlyWire side: left)
   DNa02_left = 720575940604737708       # <-- INVERTED (official FlyWire side: right)
   MN9_left = 720575940660219265         # <-- INVERTED (official FlyWire side: right)
   MN9_right = 720575940618238523        # <-- INVERTED (official FlyWire side: left)
   aDN1_right = 720575940616185531       # MATCH (right)
   aDN1_left = 720575940624319124        # MATCH (left)
   ```
2. **`code/benchmark.py` (lines 88–98)**:
   ```python
   'p9': {
       'key': 'p9',
       'name': 'P9s forward walking (100 Hz)',
       'neu_exc': [
           720575940627652358,  # P9 left   <-- INVERTED (official FlyWire side: right)
           720575940635872101,  # P9 right  <-- INVERTED (official FlyWire side: left)
       ],
   ```
3. **Stimulus groups**:
   - `code/paper-phil-drosophila/example.ipynb` Cell 25 (`#Bilateral JO-CE`) & Cell 27 (`all_JOs`, 209 IDs)
   - `code/paper-phil-drosophila/example.ipynb` Cell 10 (`sugar_GRNs`, 23 IDs) & `code/benchmark.py:61-83` (`sugar`, 21 IDs)

---

## 2. Official FlyWire Reference Releases Checked (SHA256 Verified)

Both official TSV releases from [`flyconnectome/flywire_annotations`](https://github.com/flyconnectome/flywire_annotations) are stored and hash-pinned in [`data/annotations/manifest.json`](../../data/annotations/manifest.json):

| Release | Git Tag Commit | Local Path | Rows | SHA256 |
|---|---|---|---:|---|
| **v2.1.0** | `ebd66db2596fcc39c6950fb54ea3efa00f7fe8a0` | `data/annotations/v2.1.0/Supplemental_file1_neuron_annotations.tsv` | 139,255 | `30be6c73975a70c56d930e27911f36455d3886e15abf383b78edd2a5d679e0b6` |
| **v3.1.0** | `8587524c1748ce5ef2080822a2fc890fc03bf597` | `data/annotations/v3.1.0/Supplemental_file1_neuron_annotations.tsv` | 139,248 | `9a4f8b2f843196074431ebd7cd883536afa1be86c8a4ce90970441e8be81d1be` |

---

## 3. Exact Cross-Reference Table: `DNa02`, `P9 (DNp09)`, and All Cell 3 Left/Right Pairs

All 12 named neurons exhibit **100% agreement in both `side` and `soma_(x, y, z)` coordinates between `v2.1.0` and `v3.1.0`**:

| Upstream Variable (`example.ipynb` Cell 3) | FlyWire `root_id` | Upstream Claim | Official `side` (v2.1.0 / v3.1.0) | Verification Status | v2.1.0 TSV Line | v3.1.0 TSV Line | v3 `cell_type` (v2 `hemibrain_type`) | `soma_(x, y, z)` | `top_nt` (conf) / v3 `known_nt` |
|---|---|---|:---:|:---:|---:|---:|---|---|---|
| `P9_left` *(also `benchmark.py:92`)* | `720575940627652358` | left | **right / right** | **INVERTED** | L5048 | L5048 | `DNp09` (`DNp09`) | `(158656, 49592, 5300)` | `acetylcholine` (0.8961) / `acetylcholine` |
| `P9_right` *(also `benchmark.py:93`)* | `720575940635872101` | right | **left / left** | **INVERTED** | L2566 | L2566 | `DNp09` (`DNp09`) | `(106056, 48904, 5468)` | `acetylcholine` (0.8772) / `acetylcholine` |
| `DNa02_right` | `720575940629327659` | right | **left / left** | **INVERTED** | L3391 | L3391 | `DNa02` (`DNa02`) | `(101328, 42752, 2106)` | `acetylcholine` (0.7941) / `acetylcholine` |
| `DNa02_left` | `720575940604737708` | left | **right / right** | **INVERTED** | L689 | L689 | `DNa02` (`DNa02`) | `(163432, 42464, 1075)` | `acetylcholine` (0.7908) / `acetylcholine` |
| `DNa01_right` | `720575940627787609` | right | **left / left** | **INVERTED** | L35884 | L35883 | `DNa01` (`VES006`) | `(105064, 43288, 1726)` | `acetylcholine` (0.7130) / `acetylcholine` |
| `DNa01_left` | `720575940644438551` | left | **right / right** | **INVERTED** | L28628 | L28627 | `DNa01` (`VES006`) | `(157176, 42952, 1034)` | `acetylcholine` (0.7360) / `acetylcholine` |
| `MN9_left` | `720575940660219265` | left | **right / right** | **INVERTED** | L395 | L395 | `CB0701` | `(145856, 81520, 1088)` | `acetylcholine` (0.4391) / — |
| `MN9_right` | `720575940618238523` | right | **left / left** | **INVERTED** | L1525 | L1525 | `CB0701` | `(115232, 77688, 1314)` | `acetylcholine` (0.4698) / — |
| `P9_oDN1_left` | `720575940626730883` | left | **left / left** | **MATCH** | L35549 | L35548 | `DNg97` | `(118592, 89448, 2817)` | `acetylcholine` (0.7978) / — |
| `P9_oDN1_right` | `720575940620300308` | right | **right / right** | **MATCH** | L351 | L351 | `DNg97` | `(141040, 89776, 2454)` | `acetylcholine` (0.8039) / — |
| `aDN1_right` | `720575940616185531` | right | **right / right** | **MATCH** | L35321 | L35320 | `DNg62` | `(148928, 90720, 3515)` | `acetylcholine` (0.5604) / — |
| `aDN1_left` | `720575940624319124` | left | **left / left** | **MATCH** | L39116 | L39115 | `DNg62` | `(114379, 88494, 4193)` | `acetylcholine` (0.5558) / — |

> **Version Evolution Note (`v2.1.0` -> `v3.1.0`)**: In `v2.1.0`, `P9` (`DNp09`) and `DNa02` carried their cell-type identity in `hemibrain_type` while `cell_type` and `known_nt` were blank. In `v3.1.0`, `cell_type` (`DNp09`, `DNa02`) and `known_nt` (`acetylcholine`) were populated. Crucially, neither `side` nor `soma_(x, y, z)` changed for any of the 12 neurons.

### Independent 3D Anatomical Midline Proof (`soma_x` in FlyWire `v3.1.0`)

Across all neurons with annotated soma coordinates in FlyWire `v3.1.0`:

| Official `side` | Neurons with `soma_x` | `soma_x` Min | 5th Pct | **Median** | 95th Pct | `soma_x` Max |
|---|---:|---:|---:|---:|---:|---:|
| `left` | 58,611 | 21,315 | 45,856 | **77,736** | 120,320 | 136,224 |
| `center` | 98 | 116,768 | 125,688 | **131,284** | 134,201 | 138,136 |
| `right` | 59,395 | 123,632 | 144,368 | **183,856** | 214,995 | 225,592 |

The anatomical sagittal midline lies at **`soma_x ≈ 131,284`** (`131.3k` voxels at `4 nm/voxel`, i.e., `≈ 525 µm`).
- Every neuron officially labeled `left` above (`P9_right` = 106,056; `DNa02_right` = 101,328; `DNa01_right` = 105,064; `MN9_right` = 115,232) sits cleanly on the **low-`x` (`< 120,000`, anatomical left)** side.
- Every neuron officially labeled `right` above (`P9_left` = 158,656; `DNa02_left` = 163,432; `DNa01_left` = 157,176; `MN9_left` = 145,856) sits cleanly on the **high-`x` (`> 141,000`, anatomical right)** side.
- This rules out any coordinate-convention ambiguity: in the very same Cell 3, `P9_oDN1_left/right` (`118,592` / `141,040`) and `aDN1_left/right` (`114,379` / `148,928`) follow the FlyWire convention (`left < midline < right`), confirming that `P9`, `DNa01`, `DNa02`, and `MN9` were inadvertently swapped relative to the FlyWire convention (likely from viewer-perspective left/right vs fly-anatomical left/right confusion).

---

## 4. Unilateral Stimulus Lists Found in Upstream Code

Auditing all sensory stimulation lists in `example.ipynb` and `code/benchmark.py` reveals two notable unilateral lists (both 100% consistent between `v2.1.0` and `v3.1.0`):

| Stimulus Group | Source Location | Total IDs | v2.1.0 `side` Breakdown | v3.1.0 `side` Breakdown | Observation |
|---|---|---:|---|---|---|
| **`all_JOs`** | `example.ipynb` Cell 25 (`#Bilateral JO-CE`) & Cell 27 | **209** | `{"left": 209}` | `{"left": 209}` | **Unilateral (100% left)** despite `#Bilateral JO-CE` heading and `P9_JO_CE_bilateral` output name |
| **`sugar_GRNs`** | `example.ipynb` Cell 10 | **23** | `{"left": 23}` | `{"left": 23}` | **Unilateral (100% left)** |
| **`sugar`** | `code/benchmark.py:61-83` | **21** | `{"left": 21}` | `{"left": 21}` | **Unilateral (100% left)** (21-neuron subset of Cell 10) |
| `bitter_GRNs` | `example.ipynb` Cell 15 | 42 | `{"left": 21, "right": 21}` | `{"left": 21, "right": 21}` | Balanced bilateral |
| `LC_4s` | `example.ipynb` Cell 21 | 104 | `{"left": 54, "right": 50}` | `{"left": 54, "right": 50}` | Bilateral |
| `Or56a` | `example.ipynb` Cell 34 | 39 | `{"right": 22, "left": 16, "na": 1}` | `{"right": 22, "left": 16, "na": 1}` | Bilateral (1 `na`) |

---

## 5. Scientific Impact & Mitigation in This Project

1. **Symmetric vs. Asymmetric Experiments**:
   - In the original `benchmark.py` `p9` benchmark (`100 Hz` applied symmetrically to both `P9` neurons simultaneously), swapping the two comments does not alter total population spikes.
   - However, in **any** unilateral stimulation, asymmetric left/right P9 rate scan (Exp 3B–10b), steering readout (`DNa02` L vs R), or ipsilateral vs. contralateral causal pathway mapping (Exp 4–8), copying the upstream variable names directly would silently invert **both** stimulus laterality (`P9`) and motor readout laterality (`DNa02`, `DNa01`).
   - Similarly, treating `all_JOs` or `sugar_GRNs` as bilateral stimuli would introduce unmodeled hemispheric asymmetry.
2. **Mitigation Applied Across Exp 3–10b**:
   - Starting in Exp 3 (`experiments/results/exp3/readout_annotation.csv`) and institutionalized via [`code/annotation_loader.py`](../../code/annotation_loader.py) (`ANNOTATION_VERSION=v3.1.0`) — and explicitly inherited and recorded in Exp 10b (`experiments/results/exp10b/run_metadata.json :: simulation_metadata.side_ids`) — all experiments from Exp 3 through Exp 10b map P9 inputs and DNa02 readouts strictly from official FlyWire `side` annotations:
     - `p9_left = 720575940635872101`, `p9_right = 720575940627652358`
     - `d_na02_left = 720575940629327659`, `d_na02_right = 720575940604737708`

---

## 6. Reproducible Read-Only Verification Command

```bash
~/miniforge3/envs/fly-brain-mac/bin/python release/methodological_notes/verify_hemisphere_annotations.py
# Or JSON output:
~/miniforge3/envs/fly-brain-mac/bin/python release/methodological_notes/verify_hemisphere_annotations.py --json
```

The script verifies the SHA256 digests of both official FlyWire TSVs against `data/annotations/manifest.json`, parses `example.ipynb` and `code/benchmark.py` directly, and reproduces every line number, coordinate, neurotransmitter field, and hemisphere count reported above.

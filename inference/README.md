# RISE Inference and Data Preparation

**English** | [Chinese](README.zh-CN.md)

This folder contains the inference pipeline and input conversion utilities for the released RISE model.

| File | Purpose |
| --- | --- |
| `prepare_data.py` | Converts VCF (`.vcf` / `.vcf.gz`) + a 3-column genetic map into per-chromosome HDF5 files; also provides `PairDataset` used by `predict.py`. |
| `predict.py` | Loads model weights (default: bundled `RISE.pth` inside the package), predicts relatedness classes and softmax probabilities (CSV), and exports per-bin IBD states (NPZ, default `ibd_states/`). |

> **Pip-installed commands:** After installing this inference package locally with `pip install .` (run from the `RISE_package` root directory), `python inference/prepare_data.py ...` and `python inference/predict.py ...` can be replaced by `rise-prepare ...` and `rise-infer ...` from **any** working directory. The default `--weights` automatically resolves to `RISE.pth` bundled inside the installed package (`rise_ibd/weights/RISE.pth`), so `--weights` does not need to be passed explicitly.

> **Working directory and defaults:**
> - All commands below are run **from the repository root**.
> - `--weights` defaults to `RISE.pth` bundled in the package (at `src/rise_ibd/weights/RISE.pth` in the source tree) (resolved from the script location, so passing `--data` from elsewhere works as long as default `--weights` is used).

## Class definitions

The released model outputs 9 classes:

| Class ID | Label | Meaning |
| --- | --- | --- |
| 0 | `unrelated` | Unrelated |
| 1 | `PO` | Parent–offspring |
| 2 | `FS` | Full siblings |
| 3 | `2nd` | 2nd-degree relatives |
| 4 | `3rd` | 3rd-degree relatives |
| 5 | `4th` | 4th-degree relatives |
| 6 | `5th` | 5th-degree relatives |
| 7 | `6th` | 6th-degree relatives |
| 8 | `7th` | 7th-degree relatives |

## Input requirements

### 1. VCF rules (`prepare_data.py convert`)

- **Accepted files**: `.vcf` or `.vcf.gz`.
- **Chromosomes**: autosomes 1–22 are used; non-numeric chromosome names (`X`, `Y`, `MT`) and out-of-range numbers are skipped.
- **Biallelic SNPs only**: multiallelic sites (ALT with commas), indels or non-single-base alleles, duplicate physical positions on a chromosome, or malformed GP values cause the **entire file to be rejected with an error**. Filter and deduplicate beforehand.
- **GP or GT**:
  - Each record is parsed by its own `FORMAT`: `GP` used if present; otherwise falls back to `GT` (hard call → one-hot; code prints a note that genotype uncertainty is lost). Mixed records in one file are supported.
  - `GP` must have exactly 3 comma-separated numbers, finite (no `NaN`/`inf`), and non-negative. Sum-to-1 is not renormalized.
  - `GT` recognizes only `0/0`, `0|0`, `0/1`, `0|1`, `1|0`, `1/1`, `1|1`; all other GT strings (including haploid `0`/`1`) are treated as missing.
  - Missing genotypes (`./.`, `.`, `.,.,.`, missing subfield) are encoded as **`[1/3, 1/3, 1/3]`** (kept in data, not filtered).
- **No biological QC**: no MAF, missingness-rate, or HWE filtering is performed; data quality is the user's responsibility.

### 2. Genetic map rules

- Three columns, tab- or whitespace-separated: `chr`, `pos` (bp), cumulative `cM` (**centiMorgans**, not Morgans).
- Optional header recognized by column name (case-insensitive, leading `#` ignored; accepts `chr`/`chrom`/`chromosome`, `pos`/`position`/`bp`/`physical_position`, `cM`/`cm`/`genetic_map`/`genetic_map(cm)`). Without a header, column order is `chr pos cM`.
- Lines starting with `#` other than the header are ignored.
- Within each chromosome, rows are sorted by physical position and duplicate positions keep the first row.
- Every requested chromosome (default 1–22) must have non-empty entries in the map; `pos` and `cM` must be numeric.
- Coordinates are interpolated linearly onto VCF positions; positions outside the map span are clamped to the nearest endpoint (`np.interp`). cM values are divided by 100 into Morgans and made non-decreasing via `np.maximum.accumulate`.
- The genome build must match the VCF. RISE training/benchmarks use the GRCh37 HapMap Phase II genetic map (chromosome 1 total length ~286 cM; total genome span warning range 2800–3600 cM — warnings do not abort conversion).
- Genetic map download link: 

### 3. Recommended input site set

- For whole-genome sequencing data, extracting the sites of the **1240K** panel is recommended.
- For high-density SNP arrays, provide all panel sites without MAF filtering (low-frequency variants also carry relatedness information).
- For custom panels, evaluate performance on your own data first and fine-tune if needed.

## Data preparation: VCF + map → HDF5

Run from the repository root:

```bash
python inference/prepare_data.py convert --vcf in.vcf.gz --map genetic_map.txt --out my_data
```

Options:

| Flag | Required | Description |
| --- | --- | --- |
| `--vcf PATH` | Yes | Input `.vcf` or `.vcf.gz` with GP (or GT). |
| `--map PATH` | Yes | Three-column genetic map (`chr pos cM`). |
| `--out DIR` | Yes | Output HDF5 directory (created if absent; existing chromosome files overwritten). |
| `--chroms c1 c2 ...` | No | Convert only listed chromosomes (default 1–22; debugging only — incomplete output cannot be used directly by `predict.py`). |

### HDF5 schema produced

For each chromosome `c` in 1..22, `out_dir/chromosome_{c}.h5` contains:

| Dataset | Shape | dtype | Notes |
| --- | --- | --- | --- |
| `genotype_probabilities` | `[n_samples, L_c, 3]` | `float32` (gzip compressed) | `P(0/0), P(0/1), P(1/1)` |
| `genetic_distances` | `[L_c]` | `float64` | Cumulative **Morgans** (not cM) |
| `positions` | `[L_c]` | `int64` | Physical bp positions |
| `sample_names` | `[n_samples]` | bytes (UTF-8) | VCF sample IDs |

You can also build this HDF5 layout yourself without `prepare_data.py convert`, provided `predict.py` requirements below are met.

## Inference

### HDF5 directory requirements for `predict.py`

- Directory must contain **all 22 files** `chromosome_1.h5` ... `chromosome_22.h5` (filenames are fixed).
- Each file must contain `genotype_probabilities` `[n_samples, L_c, 3]`, `genetic_distances` `[L_c]` (cumulative **Morgans**), and `sample_names` (`[n_samples]`, UTF-8 byte strings supporting `.decode('utf-8')`).
- **`sample_names` order must be identical across all 22 files**: `PairDataset` builds its name→row index map from chromosome 1 only and uses the same row index to slice every chromosome.
- `positions` is optional (used only for bp coordinates in `--dense-out` NPZ files).
- Within each file, `genetic_distances` is shared across all samples, and `L_c` can differ between chromosomes. Inference always uses **all sites without subsampling** (model bins adapt to marker density at ~1 cM per bin).

### Selecting sample pairs

Choose **exactly one** (mutually exclusive and required):

- `--pair SAMPLE_A SAMPLE_B`: a single pair.
- `--pairs pairs.txt`: text file (UTF-8). One pair per line, two sample names separated by whitespace or comma (`A B` or `A,B`); blank lines and lines starting with `#` are ignored. Each non-skipped line must have **exactly 2 names** (do not append a ground-truth label column).
- `--all`: all unordered pairwise combinations of samples in the dataset (`n*(n-1)/2` pairs; no self-pairs).

Sample IDs must exist in the HDF5 `sample_names`; missing names are reported together in a `ValueError` before inference starts.

### Commands and options

```bash
python inference/predict.py --data my_data --pairs pairs.txt
python inference/predict.py --data my_data --pair SAMPLE_A SAMPLE_B
python inference/predict.py --data my_data --all --out predictions.csv --dense-out ibd_states/
python inference/predict.py --data my_data --pairs pairs.txt --batch-size 8 --device cuda
```

| Flag | Default | Description |
| --- | --- | --- |
| `--data DIR` | `./my_data` | HDF5 directory (relative paths resolved from current working directory). |
| `--weights PATH` | Bundled `RISE.pth` inside `rise_ibd` package | Model weights file. Must be a **bare `state_dict`** loaded with `strict=True` and `weights_only=True`. |
| `--out PATH` | `predictions.csv` | Output classification CSV path. |
| `--device` | `auto` | `auto` (CUDA if available else CPU), `cpu`, or `cuda`. |
| `--batch-size N` | `1` | Pairs per inference batch (can be increased on GPU). All pairs in a batch share `L_c` (guaranteed within one HDF5 directory). |
| `--dense-out DIR` | `./ibd_states` (enabled by default) | Export directory for per-pair per-bin IBD state NPZ files. Pass `--dense-out ""` to disable IBD state export. |

### Outputs

By default, one inference run produces **two kinds of output files**: a classification CSV and per-pair IBD state NPZ files.

- **Classification CSV** (`--out`, default `predictions.csv`; UTF-8, one row per pair):
  - Columns: `sample1`, `sample2`, `pred_class` (0–8), `pred_label`, and 9 probability columns `p_unrelated`, `p_PO`, `p_FS`, `p_2nd` ... `p_7th` (softmax probabilities rounded to 4 decimals).
  - All result rows are collected in memory and written once at the end (keep memory in mind for very large `--all` runs).
- **IBD state NPZ** (`--dense-out DIR`, default `./ibd_states`; one compressed NPZ per pair named `<sample1>__<sample2>.npz`):
  - Keys use 1-based chromosome numbers `chr1`–`chr22`:
    - `chr{c}_result`: shape `[N_c, 1]`, per-bin IBD state (`argmax` over the `[IBD0, IBD1, IBD2]` posterior; integer values `0`/`1`/`2` mean IBD0/IBD1/IBD2 respectively).
    - `chr{c}_bin_lo_morgan`, `chr{c}_bin_hi_morgan`: bin start/end in cumulative Morgans.
    - `chr{c}_bin_lo_bp`, `chr{c}_bin_hi_bp`: bin start/end in bp (only when `positions` exists in the HDF5).
  - Bins are the model's 1 cM native scale with adjacent bins overlapping by 1 site; `predict.py` recomputes adaptive bin widths with `target_cM=1.0` and `bin_mode='exact'`.

### Notes on fixed defaults in `predict.py`

- `predict.py` builds `create_ibs_mamba_model()` with **default structural settings** (`num_classes=9`, `cnn_output_channels=256`, etc.) and fixed `CLASS_LABELS` for 9 classes. If you trained custom structural settings, `predict.py` will need matching adjustments to load those weights.
- `predict.py` does **not** unwrap full training checkpoints. To use a checkpoint saved by the external training script (`training/train.py` in the RISE-experiments repository), extract `model_state_dict` first:

  ```python
  import torch
  ckpt = torch.load('checkpoints/rise/checkpoint_best.pth.tar', map_location='cpu', weights_only=False)
  torch.save(ckpt['model_state_dict'], 'my_weights.pth')
  ```

  Then pass `--weights my_weights.pth`.

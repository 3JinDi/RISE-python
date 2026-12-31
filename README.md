# RISE

**English** | [中文](README.zh-CN.md)

RISE (Relatedness Inference through Sequence Encoding) is a deep-learning framework that infers relatedness directly from genotype probabilities (GPs). It jointly predicts nine relationship grades—unrelated, parent–offspring, full siblings, and second- through seventh-degree relatives—while producing multi-scale IBD posterior profiles that support downstream segment analysis and interpretation. It also maintains strong performance on challenging data, including genotypes derived from ancient DNA and degraded samples, imputed genotypes from low-coverage sequencing, and datasets with elevated genotyping error rates.

## Installation

Run either command below to install RISE with pip (the GitHub URL option works without cloning the repository; `pip install .` runs from the repository root after cloning):

```bash
pip install "git+https://github.com/3JinDi/RISE-python.git@v0.1.1"
# or, from the repository root:
# pip install .
```

This installs the required dependencies and registers the `rise-prepare` and `rise-infer` commands.

## Before running RISE

Before inference, use the data preparation script `inference/prepare_data.py` to convert VCF and genetic map into per-chromosome HDF5 files.

```bash
python inference/prepare_data.py convert --vcf example/example_95K.vcf.gz --map example/genetic_map_95k.txt --out example/h5_data
```

If you installed the package with `pip install .`, you can also use the `rise-prepare` command instead:

```bash
rise-prepare convert --vcf example/example_95K.vcf.gz --map example/genetic_map_95k.txt --out example/h5_data
```

Conversion options (`prepare_data.py convert`):

- `--vcf PATH` (required): input VCF (`.vcf` or `.vcf.gz`); only biallelic SNPs without duplicate positions are accepted. Uses `GP` when present, otherwise falls back to `GT`.
- `--map PATH` (required): genetic map file in three columns `chr pos cM` (or a header with `chr`, `pos`, `cM`); map genome build must match the VCF (the example uses GRCh37).
- `--out DIR` (required): output HDF5 directory (created automatically; existing chromosome files are overwritten).
- `--chroms c1 c2 ...` (optional, debug only): convert only listed chromosomes. Normal inference requires all 22 chromosomes.

## Quickstart

```bash
python inference/predict.py --data example/h5_data --all
```
* `example/h5_data` is the directory prefix for the HDF5 input files produced by `prepare_data.py convert`. Make sure that `chromosome_1.h5` through `chromosome_22.h5` (all 22 chromosome files) are all in the same directory.
* Because the output paths are not specified, `predictions.csv` is used by default for classification results and `ibd_states/` is used by default for IBD states. Once finished, both outputs will be generated in the current directory: `predictions.csv` and `ibd_states/` (containing one `<sample1>__<sample2>.npz` file per pair).

## RISE Options

* `--data`
	* HDF5 input directory (default `./my_data`).
* `--pair`
	* Predict a single sample pair `A B` (mutually exclusive with `--pairs` and `--all`).
* `--pairs`
	* Path to a pair list file with two sample names per line.
* `--all`
	* Predict all pairwise combinations in the dataset (no self-pairs).
* `--weights`
	* Path to a bare `state_dict` weights file (default: bundled `RISE.pth`).
* `--out`
	* Output path for the classification CSV (default `predictions.csv`).
* `--dense-out`
	* Output directory for per-pair IBD state NPZ files (default `./ibd_states`; pass `""` to disable).
* `--device`
	* Compute device (`auto`, `cpu`, or `cuda`; default `auto`).
* `--batch-size`
	* Number of sample pairs per inference batch (default `1`).

## License

MIT License

Copyright (c) 2026 3JinDi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

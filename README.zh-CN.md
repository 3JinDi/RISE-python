# RISE

[English](README.md) | **中文**

RISE（Relatedness Inference through Sequence Encoding）是一个深度学习框架，能够直接基于基因型概率（GP）推断亲缘关系。它联合预测九个亲缘等级——无亲缘关系（unrelated）、亲子（PO）、全同胞（FS）以及二级至七级亲属——同时生成多尺度的 IBD 后验分布，用于支持下游的片段分析和结果解读。该模型在具有挑战性的数据上也保持良好表现，包括古 DNA 和降解样本衍生的基因型、低覆盖度测序填充得到的基因型，以及存在较高基因型错误率的数据集。

## 安装

使用 pip 执行以下任意一条命令即可安装 RISE（用 GitHub 地址安装不需要先克隆仓库；克隆仓库后可在仓库根目录用 `pip install .` 安装）：

```bash
pip install "git+https://github.com/3JinDi/RISE-python.git@v0.1.1"
# 或者在仓库根目录执行：
# pip install .
```

安装过程会自动安装所需依赖，并注册 `rise-prepare` 和 `rise-infer` 两个命令。

## 运行前准备

推理之前，需要先使用数据准备脚本 `inference/prepare_data.py` 将 VCF 和遗传图谱转换为按染色体分文件的 HDF5。

```bash
python inference/prepare_data.py convert --vcf example/example_95K.vcf.gz --map example/genetic_map_95k.txt --out example/h5_data
```

如果已通过 `pip install .` 安装了本包，也可以等价使用 `rise-prepare` 命令：

```bash
rise-prepare convert --vcf example/example_95K.vcf.gz --map example/genetic_map_95k.txt --out example/h5_data
```

转换脚本参数说明（`prepare_data.py convert`）：

- `--vcf PATH`（必填）：输入 VCF 文件（`.vcf` 或 `.vcf.gz`），仅接受无重复坐标的双等位 SNP；有 `GP` 字段优先读取 GP，否则回退读取 `GT`。
- `--map PATH`（必填）：三列格式（`chr pos cM`）或带列名表头（`chr`、`pos`、`cM`）的遗传图谱文件；图谱的参考基因组版本必须与 VCF 一致（样例使用 GRCh37）。
- `--out DIR`（必填）：HDF5 输出目录（不存在会自动创建；同名染色体文件会被覆盖）。
- `--chroms c1 c2 ...`（可选，仅调试）：只转换指定染色体。正常推理必须包含全部 22 条染色体。

## 快速开始

```bash
python inference/predict.py --data example/h5_data --all
```
* `example/h5_data` 是输入 HDF5 数据的目录前缀（由 `prepare_data.py convert` 转换生成）。请确保 `chromosome_1.h5` 至 `chromosome_22.h5` 这 22 个染色体文件都放在同一个目录下。
* 由于未指定输出路径，分类结果默认使用 `predictions.csv`，IBD 状态目录默认使用 `ibd_states/`。运行完成后，将在当前目录下生成 `predictions.csv` 和 `ibd_states/`（内含每个样本对对应的 `<sample1>__<sample2>.npz` 文件）。

## 参数说明

* `--data`
	* HDF5 输入目录（默认 `./my_data`）。
* `--pair`
	* 预测单个样本对（与 `--pairs`、`--all` 互斥，三选一必填）。
* `--pairs`
	* 样本对列表文件路径（每行两个样本名）。
* `--all`
	* 预测所有样本的两两组合（不含自身配对）。
* `--weights`
	* 裸 `state_dict` 权重文件路径（默认使用内置 `RISE.pth`）。
* `--out`
	* 分类结果 CSV 输出路径（默认 `predictions.csv`）。
* `--dense-out`
	* IBD 状态 NPZ 输出目录（默认 `./ibd_states`，传 `""` 关闭）。
* `--device`
	* 计算设备（`auto`、`cpu` 或 `cuda`，默认 `auto`）。
* `--batch-size`
	* 每次前向推理的样本对数量（默认 `1`）。

## 许可协议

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

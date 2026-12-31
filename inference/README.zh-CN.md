# RISE 推理与数据准备说明

[英文版](README.md) | **中文版**

本目录包含发布版 RISE 模型的推理流程与输入数据转换工具（核心代码位于 `src/rise_ibd/inference/`）。

| 文件 | 作用 |
| --- | --- |
| `prepare_data.py` | 将 VCF（`.vcf` / `.vcf.gz`）和三列遗传图谱转换为按染色体分文件的 HDF5；同时提供 `predict.py` 使用的 `PairDataset` 数据读取类。 |
| `predict.py` | 加载模型权重（默认使用包内内置的 `RISE.pth`），预测亲缘关系类别与 softmax 概率（CSV），并导出逐 bin IBD 状态（NPZ，默认目录 `ibd_states/`）。 |

> **pip 安装后的命令**：在本推理包根目录执行 `pip install .` 完成本地安装后，可以在**任意工作目录**下用 `rise-prepare ...` 和 `rise-infer ...` 替代 `python inference/prepare_data.py ...` 和 `python inference/predict.py ...`。不传 `--weights` 时，默认会自动加载安装包内内置的 `RISE.pth`（位于包目录 `rise_ibd/weights/RISE.pth`），无需手动指定路径。

> **工作目录与默认值约定：**
> - 下面的 `python inference/...` 脚本命令默认在**仓库根目录**下执行；`rise-*` 命令不受工作目录限制。
> - 默认权重为随包内置的 `RISE.pth`（源码树中位于 `src/rise_ibd/weights/RISE.pth`）。无论当前在哪个目录运行，只要使用默认 `--weights`，都能自动定位到它。

## 类别定义

发布模型输出 9 个类别：

| 类别编号 | 标签字符串 | 含义 |
| --- | --- | --- |
| 0 | `unrelated` | 无亲缘关系 |
| 1 | `PO` | 亲子 |
| 2 | `FS` | 全同胞 |
| 3 | `2nd` | 二级亲属 |
| 4 | `3rd` | 三级亲属 |
| 5 | `4th` | 四级亲属 |
| 6 | `5th` | 五级亲属 |
| 7 | `6th` | 六级亲属 |
| 8 | `7th` | 七级亲属 |

## 输入数据要求

### 1. VCF 规则（用于 `prepare_data.py convert`）

- **支持的文件格式**：`.vcf` 或 `.vcf.gz`。
- **染色体范围**：只使用 1–22 号常染色体；非数字染色体名（如 `X`、`Y`、`MT`）以及超出 1–22 范围的编号会被跳过。
- **仅限双等位 SNP**：多等位位点（ALT 含逗号）、indel 或非单碱基等位基因、同一条染色体内的重复物理坐标，或格式异常的 GP 数值，都会导致**整个文件报错并被拒绝**。请先自行过滤与去重。
- **GP 或 GT 解析规则**：
  - 逐条记录按自身的 `FORMAT` 解析：有 `GP` 字段用 GP；没有则回退使用 `GT`（硬基因型呼叫转 one-hot；程序会打印提示说明基因型不确定性丢失）。同一文件中允许两种记录混合存在。
  - `GP` 必须恰好包含 3 个逗号分隔的数值，必须有限（不含 `NaN` 或 `inf`）且非负；程序**不会**把 GP 重新归一化为和等于 1。
  - `GT` 只识别 `0/0`、`0|0`、`0/1`、`0|1`、`1|0`、`1/1`、`1|1`；其他所有 GT 写法（包括单倍体 `0` / `1`）都按缺失处理。
  - 缺失基因型（如 `./.`、`.`、`.,.,.` 或缺失子字段）统一编码为 **`[1/3, 1/3, 1/3]`**，保留在数据中而不滤除。
- **不做生物学层面的 QC**：工具不执行 MAF、缺失率或哈温平衡（HWE）过滤，输入数据质量由用户自行负责。

### 2. 遗传图谱规则

- 三列数据，以制表符或空白分隔：`chr`（染色体）、`pos`（物理坐标 bp）、累积 `cM`（单位为**厘摩 cM**，不是 Morgans）。
- 表头可选：有表头时按列名识别（不区分大小写，忽略行首 `#`；染色体列接受 `chr`/`chrom`/`chromosome`，物理位置列接受 `pos`/`position`/`bp`/`physical_position`，遗传图列接受 `cM`/`cm`/`genetic_map`/`genetic_map(cm)`）。无表头时严格按 `chr pos cM` 顺序解析。
- 除表头外其他以 `#` 开头的注释行会被忽略。
- 每条染色体内部的行按物理坐标排序；若图谱自身存在重复坐标行，保留第一行。
- 默认请求的每一条染色体（1–22）在图谱中都必须有非空记录，且 `pos` 和 `cM` 必须为数值。
- 坐标通过线性插值（`np.interp`）映射到 VCF 位点上；超出图谱范围的坐标被截断到最近的端点值。cM 数值除以 100 转成 Morgans，并通过 `np.maximum.accumulate` 保证单调不减。
- 遗传图谱的基因组版本（genome build）必须与 VCF 一致。RISE 训练与基准评测使用 **GRCh37 的 HapMap Phase II 遗传图谱**（1 号染色体总长 ~286 cM；全基因组跨度参考正常范围为 2800–3600 cM，超出时仅打印警告而不中止转换）。
- 遗传图谱下载链接：待补充

### 3. 输入位点集合建议

- **全基因组测序（WGS）数据**：建议抽取 **1240K** 捕获面板的位点作为输入。
- **高密度 SNP 芯片数据**：提供该面板的全部位点即可，**无需进行 MAF 过滤**（低频位点同样携带亲缘关系信息）。
- **自行开发的面板**：建议先在自身数据上评估模型表现，如不满足需求再进行迁移微调。

## 数据准备：VCF + 遗传图谱 → HDF5

在仓库根目录执行（未 pip 安装时）：

```bash
python inference/prepare_data.py convert --vcf in.vcf.gz --map genetic_map.txt --out my_data
```

pip 安装后（任意目录均可执行）：

```bash
rise-prepare convert --vcf in.vcf.gz --map genetic_map.txt --out my_data
```

参数说明：

| 参数 | 是否必填 | 说明 |
| --- | --- | --- |
| `--vcf PATH` | 是 | 输入 `.vcf` 或 `.vcf.gz` 文件（含 GP，或回退读取 GT） |
| `--map PATH` | 是 | 三列遗传图谱文件（`chr pos cM`） |
| `--out DIR` | 是 | 输出 HDF5 目录（不存在则自动创建；同名染色体文件已存在时会被覆盖） |
| `--chroms c1 c2 ...` | 否 | 只转换列出的染色体（默认 1–22；仅限调试用——不完整的染色体输出不能直接交给 `predict.py` / `rise-infer` 运行） |

### 生成的 HDF5 字段结构

对于第 `c` 号染色体（1–22），`out_dir/chromosome_{c}.h5` 包含：

| 数据集 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| `genotype_probabilities` | `[n_samples, L_c, 3]` | `float32`（gzip 压缩） | 每个位点的 GP，顺序为 `P(0/0), P(0/1), P(1/1)` |
| `genetic_distances` | `[L_c]` | `float64` | 累积遗传距离，单位为 **Morgans**（不是 cM） |
| `positions` | `[L_c]` | `int64` | 物理坐标（bp） |
| `sample_names` | `[n_samples]` | bytes（UTF-8 编码） | 来自 VCF 的样本 ID |

你也可以不使用 `prepare_data.py convert`，自行构建符合上述结构的 HDF5，只要满足下方 `predict.py` 的读取要求即可。

## 运行推理

### `predict.py`（或 `rise-infer`）对 HDF5 目录的要求

- 目录必须包含**全部 22 个文件** `chromosome_1.h5` … `chromosome_22.h5`（文件名固定）。
- 每个文件必须包含 `genotype_probabilities`（形状 `[n_samples, L_c, 3]`）、`genetic_distances`（形状 `[L_c]`，累积 **Morgans**）以及 `sample_names`（形状 `[n_samples]`，支持 `.decode('utf-8')` 的 UTF-8 字节串）。
- **全部 22 个文件中的 `sample_names` 顺序必须完全一致**：`PairDataset` 只根据 1 号染色体建立“样本名 → 行号”索引映射，并用同一个行号去切取其余染色体。
- `positions` 为可选字段（仅在 `--dense-out` 导出的 NPZ 中用于写入 bp 坐标）。
- 每个文件内 `genetic_distances` 对该染色体所有样本共享，不同染色体的 `L_c` 可以不同。推理始终使用**全部位点、不做随机子抽样**（模型按标记密度自适应划分约 1 cM 的窗口）。

### 指定样本对的三种方式

必须从以下三种方式中**恰好选择一种**（三者互斥且必填其一）：

- `--pair SAMPLE_A SAMPLE_B`：只预测指定的单个样本对。
- `--pairs pairs.txt`：文本文件（UTF-8）。每行一对，两个样本名之间用空白或逗号分隔（`A B` 或 `A,B` 均可）；空行和以 `#` 开头的行会被忽略。每个有效行必须**恰好包含 2 个名字**（不要追加真实关系标签列）。
- `--all`：数据集内所有样本的无序两两组合（共 `n*(n-1)/2` 对，不包含样本与自身配对）。

所有样本 ID 都必须存在于 HDF5 的 `sample_names` 中；如果存在不存在的 ID，会在推理开始前一次性合并抛出一个 `ValueError` 报告全部缺失名单。

### 运行命令与参数

未 pip 安装时（在仓库根目录执行）：

```bash
python inference/predict.py --data my_data --pairs pairs.txt
python inference/predict.py --data my_data --pair SAMPLE_A SAMPLE_B
python inference/predict.py --data my_data --all --out predictions.csv --dense-out ibd_states/
python inference/predict.py --data my_data --pairs pairs.txt --batch-size 8 --device cuda
```

pip 安装后（任意目录执行）：

```bash
rise-infer --data my_data --pairs pairs.txt
rise-infer --data my_data --pair SAMPLE_A SAMPLE_B
rise-infer --data my_data --all --out predictions.csv --dense-out ibd_states/
rise-infer --data my_data --pairs pairs.txt --batch-size 8 --device cuda
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data DIR` | `./my_data` | HDF5 目录（相对路径相对于当前工作目录解析） |
| `--weights PATH` | 包内内置的 `RISE.pth` | 模型权重文件，必须是**裸 `state_dict`**，以 `strict=True` 与 `weights_only=True` 加载 |
| `--out PATH` | `predictions.csv` | 输出分类结果 CSV 文件的路径 |
| `--device` | `auto` | 计算设备：`auto`（有 CUDA 则用 CUDA，否则用 CPU）、`cpu` 或 `cuda` |
| `--batch-size N` | `1` | 每次推理前向的样本对数量（在 GPU 上可适当调大）。同一批内所有样本对共享各染色体位点数 `L_c`（同一 HDF5 目录内天然保证一致） |
| `--dense-out DIR` | `./ibd_states`（默认开启） | 逐 bin IBD 状态 NPZ 的导出目录，按样本对逐个文件导出；传 `--dense-out ""` 可关闭 IBD 状态导出 |

### 输出结果说明

默认运行一次推理会同时产生**两类结果文件**：分类结果 CSV 和逐 bin IBD 状态 NPZ。

- **分类结果 CSV**（`--out`，默认 `predictions.csv`；UTF-8 编码，每个样本对一行）：
  - 列名依次为：`sample1`、`sample2`、`pred_class`（0–8）、`pred_label`，以及 9 个概率列 `p_unrelated`、`p_PO`、`p_FS`、`p_2nd` … `p_7th`（softmax 概率，保留 4 位小数）。
  - 所有结果行先收集在内存中，最后一次性写出到文件（大规模使用 `--all` 时需留意内存占用）。
- **IBD 状态 NPZ**（`--dense-out DIR`，默认 `./ibd_states`；每个样本对一个压缩 NPZ，命名为 `<sample1>__<sample2>.npz`）：
  - 键名使用 1 起始的染色体编号 `chr1`–`chr22`：
    - `chr{c}_result`：形状 `[N_c, 1]`，每个 bin 的 IBD 结果（对 `[IBD0, IBD1, IBD2]` 后验取 `argmax`，整数值 `0`/`1`/`2` 分别对应 IBD0/IBD1/IBD2）。
    - `chr{c}_bin_lo_morgan`、`chr{c}_bin_hi_morgan`：每个 bin 的起止累积遗传坐标（单位 Morgans）。
    - `chr{c}_bin_lo_bp`、`chr{c}_bin_hi_bp`：每个 bin 的起止物理坐标（单位 bp，仅当 HDF5 中存在 `positions` 字段时写入）。
  - bin 采用模型的 1 cM 原生尺度，相邻 bin 重叠 1 个位点；`predict.py` 会以 `target_cM=1.0` 和 `bin_mode='exact'` 重新计算自适应分箱宽度来精确对齐坐标。

### `predict.py` 的固定默认值注意事项

- `predict.py` 使用**默认结构参数**（`num_classes=9`、`cnn_output_channels=256` 等）构建 `create_ibs_mamba_model()`，并使用固定的九类 `CLASS_LABELS`。如果你在训练时自定义了不同的结构维度，需要同步修改这里的模型构建参数才能加载对应权重。
- `predict.py` **不会**自动解包完整的训练 checkpoint。如果要使用外部训练脚本（`RISE-experiments` 仓库的 `training/train.py`）保存的 checkpoint，请先提取其中的 `model_state_dict`：

  ```python
  import torch
  ckpt = torch.load('checkpoints/rise/checkpoint_best.pth.tar', map_location='cpu', weights_only=False)
  torch.save(ckpt['model_state_dict'], 'my_weights.pth')
  ```

  然后在运行时加上 `--weights my_weights.pth` 指定该文件。

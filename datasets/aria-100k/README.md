# Aria-100k

Aria v0.1.3 使用的二声部符号乐谱数据。每格对应一个十六分音符，保留上下外声部的音高、起音、延续和休止。单音旋律归入上声部。数据不含音频、和弦名、人工乐句标签或模型参数。

| 划分 | 谱面份数 | 作品分组 | 十六分格数 |
|---|---:|---:|---:|
| train | 100000 | 16514 | 46395998 |
| valid | 128 | 128 | 79808 |
| test | 512 | 512 | 325956 |

训练集包含同一作品的不同编配，73595份训练谱只出现上声部。作品分组和谱面指纹在三个划分之间均无交叉。局部旋律仍可能重复。原有的上声部连续32个半音差检查发现，6份验证谱、28份测试谱有片段在训练集中出现。逐项记录见压缩包内的 `旋律重合.json`。

## 获取和校验

[音符与索引 ZIP](https://github.com/77zmf/Aria/raw/refs/heads/main/datasets/aria-100k/aria-100k.zip) · [可选曲谱库 XZ](https://github.com/77zmf/Aria/raw/refs/heads/main/datasets/aria-100k/scores.sqlite.xz) · [SHA256 清单](manifest.json)

克隆仓库后，在仓库根目录选择下面一条命令运行。脚本只依赖 Python 3.12 标准库，先检查压缩包和解压内容的 SHA256，再写入新目录。不会启动训练。

```sh
# 常规读谱、训练与验证
python3 datasets/aria-100k/unpack.py

# 如需查询谱面和节拍信息，改用此命令同时还原 SQLite
python3 datasets/aria-100k/unpack.py --with-db
```

默认输出到仓库根目录的 `corpus/`。已有目录不会被覆盖。另选目录时使用 `--output`，并把 `ARIA_DATA_ROOT` 指向解压后的目录。只下载 ZIP 时也可直接将其内容解压到空的 `corpus/`。解压结果的第一层目录是 `实验`。

## 文件与编码

- `实验/13 音符关系/运行` 含 train、valid、test 三组 `.notes` 与 `.index.npz`。训练和验证使用原版字节文件，测试谱按相同规则从原留出集转换。原版 `数据.json` 保留训练和验证指纹，三组完整校验信息见外层清单。
- `实验/11 十万首曲库/数据` 含分组清单、来源统计、筛选和重合记录。CSV 第 i 条数据对应索引第 i 项。可选数据库只保留上述100640份入选谱，`scores.grid` 按每格五个无符号字节存放上音、下音、起音位、小节长度和小节内位置。音高使用 MIDI 编号，0 表示无声。起音位的低两位依次对应上、下声部。
- `.notes` 按每格两个无符号字节存放上、下声部。0 为休止，1 至 88 为起音，89 至 176 为延续。对非零值 n，琴键编号为 `(n - 1) % 88 + 21`。`offsets` 以格为单位。`paired` 表示该谱至少有一格下声部发声，CSV 的 `dual` 另有时长和起音数量门槛。

以下示例在仓库根目录读取第一份训练谱，只依赖 NumPy 和仓库内的路径定义。

```python
import numpy as np
from paths import RUN

i = 0
with np.load(RUN / "train.index.npz", allow_pickle=False) as index:
    start, stop = index["offsets"][i:i+2]
notes = np.memmap(RUN / "train.notes", mode="r", dtype=np.uint8).reshape(-1, 2)
print(notes[start:stop][:16])
```

## 数据来源

本数据由 Phillip Long、Zachary Novack、Julian McAuley、Taylor Berg-Kirkpatrick 发布的 [PDMX v2.0](https://doi.org/10.5281/zenodo.15571083) 加工得到。上游数据集标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。各谱面的原始许可字段保留在 CSV 中。筛选排除许可冲突，仅保留来源标记为 publicdomain 或 cc-zero 的谱面，再做外声部投影、十六分格量化、去重与按作品分组。音色程序号为0并不保证曲谱原作专为钢琴而写。

引用见 [PDMX 论文](https://arxiv.org/abs/2409.10831) 和[上游关联论文](https://arxiv.org/abs/2410.02084)。以下为上游原始文件。直接使用 Aria-100k 无需另行下载。

| 原始文件 | Zenodo MD5 |
|---|---|
| [PDMX.csv](https://zenodo.org/records/15571083/files/PDMX.csv?download=1) | `30392ccf38bb63ce70e7afae70f9c88c` |
| [data.tar.gz](https://zenodo.org/records/15571083/files/data.tar.gz?download=1) | `f38dfa7b75f95e5a3d8d70459c1f9b72` |

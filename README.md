# Aria v0.1.3

二声部符号音乐模型，使用十六分音符网格。仓库提供 [Aria-100k 数据集](datasets/aria-100k/)，模型权重另备。不会自动启动训练。

## 只读自检

在 Apple Silicon Mac 和 Python 3.12 环境下运行。默认使用 MLX 的 CPU 后端。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B check.py
```

自检用内存构造的音符和随机参数核对时间对齐、填充遮罩、概率归一化、局部关系矩阵、因果性、原始乐思及 MusicXML 时值。自检不调用优化器，不读取个人曲库，不生成文件。通过自检只说明这些代码路径可执行。新版的训练稳定性与创作效果尚未验证。

## 从读谱到续写

- `notes.py` 保留 v0.1.1 的列编码、五层递归和延迟块记忆。0 为休止，1 至 88 为起音，89 至 176 为延续，177 为起始符。上声部只看前文，下声部还能读取刚确定的上声部事件。
- `model.py` 将 [DINOv3](https://arxiv.org/abs/2508.10104) 的自监督方法改写为谱面任务。输入只有音符。全段教师使用学生参数的指数移动平均。学生看移调并连续遮挡的长片段和其中的32格短片段。全段与局部分别使用独立原型头，教师目标在批内用 Sinkhorn 归一化。被遮住的列按原位置对齐，真实休止参与学习，填充不参与。
- `train.py` 的总损失为下一步交叉熵加 0.10 倍全段蒸馏、0.15 倍遮挡列蒸馏和 0.50 倍 Gram 损失。先对每格隐向量做单位化，再比较有效位置之间的两两内积，忽略对角线。锚点从初始教师开始，每512步从移动平均教师复制一次。上述权重和周期是初始设定。教师、锚点与学生分别保存。生成只调用学生。
- `compose.py` 从一个上声部乐思构造有限候选，包括整段移调、改单音及移动一个起音的位置。用模型向量相似度和段落连接图传播候选概率，开头固定为原乐思。参考谱提供音级、音程、起音间距、低音动作及纵向音程分布。风格标定后用前向过滤、后向采样选出整条候选序列，再逐格补写下声部。这里的扩散是图上的概率传播，坍缩对应整条路径的条件采样。变奏方式与风格统计由代码指定，尚未学到任意曲式或风格。

## 本地材料

[Aria-100k](datasets/aria-100k/) 包含100000份训练谱、128份验证谱和512份测试谱。首次使用可在仓库根目录执行以下命令，校验并解压到默认的 `corpus/`。如需 SQLite 曲谱库，在命令后加 `--with-db`。

```sh
python3 datasets/aria-100k/unpack.py
```

已有曲库时，把 `ARIA_DATA_ROOT` 指向含有“实验”文件夹的项目根目录。程序读取其下的 `实验/13 音符关系/运行/train.notes` 与 `train.index.npz`。训练恢复还会核对 `数据.json` 等输入的指纹。切勿在已有曲库上重复运行材料构建脚本。

```sh
export ARIA_DATA_ROOT="$HOME/Documents/ChatGPT/音乐生成模型"
```

默认从随机参数开始。若要沿用旧主干，可在首次训练前将 `ARIA_INIT` 指向已保存的 v0.1.1 完整 checkpoint.safetensors。只载入匹配数据指纹的模型参数。后续恢复时保持原配置和文件不变。

从原始材料重建时，另用空目录作为 `ARIA_DATA_ROOT`。将 [PDMX v2.0](https://doi.org/10.5281/zenodo.15571083) 的 PDMX.csv 与 data.tar.gz 放在该目录下的 `实验/11 十万首曲库/来源`。旧版去重还需要 `实验/08 连续续写/结果` 下的分曲.json与数字.npz。首次建库没有这两个文件时，可显式设置 `ARIA_NEW_CORPUS=1` 跳过旧留出集比对，所得划分可能不同。依次运行 archive.py、split.py、material.py，只在新目录建库。材料出处为 Phillip Long、Zachary Novack、Julian McAuley 和 Taylor Berg-Kirkpatrick 的 [PDMX](https://arxiv.org/abs/2409.10831)，另见[相关数据论文](https://arxiv.org/abs/2410.02084)。

## 手动使用

以下训练命令仅供决定恢复训练后使用。每次明确指定新增步数，默认目标为单个 CPU 核心的8%，按批间休眠调节。新目录与旧版训练进程相互独立。

```sh
python train.py --steps 100
```

断点写入 `runs/distill/state.safetensors`。同一配置再次运行将从断点继续。创建 `runs/distill/PAUSE` 可在批次边界暂停。单独运行 `--baseline` 时关闭自监督项，保存到 `runs/baseline`。两者均不读取测试集。

将创作参数写在本地 spec.json。motif 每项按琴键编号、持续格数填写，0 表示休止。乐思共1至4个完整的4/4小节。reference 取训练曲库中从0开始的曲谱序号，优先用有两个声部的参考谱。slots 是乐思段落数，links 在相邻段落之外增加对应位置之间的联系。strength 控制参考谱的影响，可在0至4之间调节。

```json
{"motif":[[60,4],[62,4],[64,4],[60,4]],"reference":0,"slots":8,"links":[[0,4],[1,5]],"strength":1.0,"seed":42}
```

```sh
python compose.py spec.json --checkpoint runs/distill/state.safetensors --out piece-01
```

输出目录应为新路径。score.musicxml 为二声部五线谱，plan.json 记录候选音序、风格标定前的各位置概率、实际选择和随机种子。固定种子并调节 strength 可检查同一乐思下的风格差别。

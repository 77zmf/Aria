# Aria v0.1.4 与 v0.1.5 对照训练

本分支同时保留原版和可反复修改草稿的新版。在准备好依赖的训练机上运行 `sh run_ab.sh`，默认每组50000步。两组读取同一批谱并单独保存权重。[训练方法、评估口径和盲听](COMPARISON.md)包括首次安装、暂停与续训说明。

查看 `runs/ab-014-015/report.md` 获取两组在相同步数下的结果。文末的历史成绩只涉及旧版读谱网络。当前对照实验尚无实测结论。

## 版本关系

`VERSION` 保留旧规划器的0.1.4，原读谱器的断点格式为0.1.3。新增的 `revision.py` 使用0.1.5。作曲时自动识别权重格式，旧权重仍可以按原方式生成。下文的 `train.py` 是原版单组训练入口。

二声部符号音乐模型，使用十六分音符网格。仓库提供 [Aria-100k 数据集](datasets/aria-100k/)，模型权重另备。不会自动启动训练。

## 从一个乐思到第8小节的呼应

v0.1.4更新作曲规划器。读谱网络、训练代码、权重格式仍为v0.1.3。可直接加载已有的蒸馏版或基线版学生权重。独立源码包不含曲库、日志和权重，[曲库与解压工具](https://github.com/77zmf/Aria/tree/main/datasets/aria-100k)单独提供。

[示例](example-structure.json)把第2小节的两种写法Do Re Mi Do、Do Re Fa Do放进同一份方案，比较后续每一小节的候选概率。两个乐思的开头和末音都相同。将 `continuity` 设为0，只保留从第2小节到第8小节的呼应，可以单独检查远距离影响。结构参数和概率含义见[规划器说明](PLANNER.md)。

```sh
python compose.py example-structure.json --checkpoint runs/distill/best.safetensors --out piece-structure
```

## 只读自检

在 Apple Silicon Mac 和 Python 3.12 环境下运行。默认使用 MLX 的 GPU 后端，设置 `ARIA_DEVICE=cpu` 可改用 CPU。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest -v test_planner
python -B check.py
```

数学测试仅需NumPy，包含完整路径枚举、交叉呼应及64段边界检查。MLX自检用内存构造的音符和随机参数核对时间对齐、填充遮罩、概率归一化、局部关系矩阵、因果性、原始乐思及 MusicXML 时值。自检不调用优化器，不读取个人曲库，不生成文件。通过自检只说明这些代码路径可执行。文末保留v0.1.3的训练记录。

## 从读谱到续写

- `notes.py` 保留 v0.1.1 的列编码、五层递归和延迟块记忆。0 为休止，1 至 88 为起音，89 至 176 为延续，177 为起始符。上声部只看前文，下声部还能读取刚确定的上声部事件。
- `model.py` 将 [DINOv3](https://arxiv.org/abs/2508.10104) 的自监督方法改写为谱面任务。输入只有音符。全段教师使用学生参数的指数移动平均。学生看移调并连续遮挡的长片段和其中的32格短片段。全段与局部分别使用独立原型头，教师目标在批内用 Sinkhorn 归一化。被遮住的列按原位置对齐，真实休止参与学习，填充不参与。
- `train.py` 的总损失为下一步交叉熵加 0.10 倍全段蒸馏、0.15 倍遮挡列蒸馏和 0.50 倍 Gram 损失。先对每格隐向量做单位化，再比较有效位置之间的两两内积，忽略对角线。锚点从初始教师开始，每512步从移动平均教师复制一次。初始锚点是随机参数，所以 Gram 损失在锚点第一次刷新后才计入。每批32首，AdamW 峰值学习率 1.5e-3，先线性预热500步，再按余弦衰减到第50000步的5%。上述权重和周期是初始设定。教师、锚点与学生分别保存。生成只调用学生。
- `compose.py` 从一个上声部乐思构造有限候选，包括整段移调、改单音及移动一个起音的位置。用模型向量相似度和段落连接图传播候选概率，开头固定为原乐思。参考谱提供音级、音程、起音间距、低音动作及纵向音程分布。新版默认由 `planner.py` 计算相邻衔接和跨段呼应，再逐格补写下声部。下声部沿用原有强拍起音和上声部休止时的延续规则。设置 `"planner": "classic"` 可回到v0.1.3的图扩散和前向过滤、后向采样流程。
- `planner.py` 保留开头，逐步传播乐思。它根据相对音高、起音、休止和读谱网络表示计算变体关系。已选乐思会直接影响后面被指定为呼应的位置。候选生成、相似度公式、呼应权重由程序设定。当前没有用新任务训练读谱网络。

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

训练需手动启动，每次明确指定新增步数。`--cpu` 可按批间休眠限制主进程占用的 CPU 比例，默认不限。

```sh
python train.py --steps 50000
python train.py --steps 50000 --baseline
```

断点写入 `runs/distill/state.safetensors`。同一配置再次运行将从断点继续，改动代码或配置后需换新目录。创建 `runs/distill/PAUSE` 可在批次边界暂停。单独运行 `--baseline` 时关闭自监督项，保存到 `runs/baseline`。

每 500 步（`--every`）在验证集上计算上、下声部的下一步交叉熵与准确率，追加到 `valid.jsonl`，并把交叉熵最低的断点另存为 `best.safetensors`。训练进度写入 `train.jsonl`。两者均不读取测试集。运行 `python progress.py` 后打开 http://127.0.0.1:8790 可查看进度和曲线。

将创作参数写在本地 spec.json。motif 每项按琴键编号、持续格数填写，0 表示休止。乐思共1至4个完整的4/4小节。reference 取训练曲库中从0开始的曲谱序号，优先用有两个声部的参考谱。slots 是乐思段落数，links 在相邻段落之外增加对应位置之间的联系。strength 控制参考谱的影响，可在0至4之间调节。

```json
{"motif":[[60,4],[62,4],[64,4],[60,4]],"reference":10,"slots":8,"links":[[0,4],[1,5]],"strength":1.0,"seed":42}
```

```sh
python compose.py spec.json --checkpoint runs/distill/best.safetensors --out piece-01
```

输出目录应为新路径。score.musicxml 为二声部五线谱，plan.json 记录候选音序、风格标定前的各位置概率、实际选择和随机种子。固定种子并调节 strength 可检查同一乐思下的风格差别。在 spec.json 中加 `"downbeat": false` 可恢复逐格自由采样的下声部，此时下声部常整段休止。

## v0.1.3读谱网络的训练结果

以下数据沿用原版记录，仅评价读谱网络的下一步预测。v0.1.4的结构规划及听感尚未用这批训练权重评测。

2026-12-18 在 Apple M5 Pro 上用上述设置各训练 50000 步（约16轮）。验证集共128份谱，测试集未使用。

| 运行 | 最佳步数 | 平均交叉熵 | 上声部交叉熵 / 准确率 | 下声部交叉熵 / 准确率 | 用时 |
|---|---:|---:|---:|---:|---:|
| 蒸馏 | 48500 | 0.764 | 0.893 / 75.1% | 0.634 / 83.2% | 14.5 分钟 |
| 基线 | 49500 | 0.760 | 0.886 / 75.0% | 0.634 / 83.3% | 6 分钟 |

两者相差在验证集规模的波动范围内，自监督项在此规模下未带来提升。验证曲线到结束仍缓慢下降，未见过拟合。模型约9.7万参数。

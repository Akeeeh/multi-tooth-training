# 多牙荧光语义分割 · U-Net

**[快速运行](#环境与第一次运行)** · [模型对比](#模型对比) · [数据流图](#数据流图) · [网络结构](NETWORK.md) · [项目主页](https://github.com/Akeeeh)

用 PyTorch 从一张多牙 RGB 荧光照片生成**牙面可见紫红色荧光区域**的概率图、二值掩膜和叠加图。项目面向智能牙刷的图像分析实验，计划每张照片包含 4–6 颗牙。牙龈及无目标荧光的区域标为背景。

**当前进度**　已用合成数据验证 CPU 训练、恢复、评估和预测流程。仓库不提供真实照片、标注或训练好的识别权重。尚无真实数据精度与临床验证结果。无可见目标荧光不能用于判断无菌斑。

[实验方案与依据](AGENT_README.md) · [网络结构](NETWORK.md) · [数据清单模板](manifest.template.csv) · [验证记录与已知问题](VERIFICATION.md)

## 模型对比

**YOLO 逐块圈出荧光，U-Net 把有荧光的地方涂白。** 两种方法都能生成一张黑白图。YOLO 还能单独指出每一块在哪里、对这次判断有多大把握。

假设一张照片拍到 5 颗牙，左边一颗有 2 块荧光，右边一颗有 1 块。假如都识别正确，YOLO 会分别圈出 **3 块**，U-Net 会在同一张图上涂白这 **3 处**。如果两块紧挨在一起，YOLO 可以给它们各画一条轮廓，U-Net 的白色区域可能连成一片。

| 想了解什么 | [YOLOv8n-seg · 实例分割](https://github.com/Akeeeh/tooth-fluorescence-yolo#数据流图) | [改进 U-Net · 语义分割](https://github.com/Akeeeh/tooth-fluorescence-unet#数据流图) |
|---|---|---|
| 模型在回答什么问题 | 有几块荧光？每块在哪里？ | 照片上哪些像素属于荧光？ |
| 怎么标注训练照片 | 沿每块荧光的边缘描一圈，每块在 TXT 里占一行 | 把所有荧光涂白，其他地方涂黑，保存为与原图同尺寸的 PNG |
| 能看到什么结果 | 荧光块总数、每块的位置和分数，以及合并后的黑白图 | 每个像素属于荧光的概率，以及按概率生成的黑白图 |
| 什么时候优先选它 | 想数荧光块，或逐块查看模型的判断 | 只想看荧光分布和总面积，或手头已有黑白标注图 |
| 哪些地方容易出错 | 小块可能因分数低被过滤，靠得很近的两块也可能被当成重复结果 | 相邻区域可能连在一起，细小区域可能在缩图或去噪时消失 |

**两种方法都能统计荧光像素总数。** 上例中的 3 块荧光分布在 2 颗牙上，两个项目目前都不会自动给牙齿编号。要计算每颗牙有多少比例的表面发光，还得先标出每颗牙的可见牙面。

<details>
<summary>展开查看网络结构、训练参数和公平对比方法</summary>

以下是两个项目的默认设置和建议起点，可以按实验需要调整。目前只有合成数据的流程验证，尚无同一批真实照片上的对照结果，无法判定哪种方法更准。

| 项目 | YOLOv8n-seg | 改进 U-Net |
|---|---|---|
| 网络结构 | 融合不同尺度的特征，预测框、分数和掩膜系数，用共享原型生成各块掩膜 | 五尺度编码、四级解码，跳跃连接保留细节。默认 E0，E2 增加注意力和红通道门控 |
| 参数量 | 单类未融合模型约 326 万 | E0 约 294 万，E2 约 296 万 |
| 输入 | 默认尺寸参数 640，等比缩放并补边 | 等比缩放并补边至 512 × 512 |
| 训练起点 | 建议用通用分割预训练权重微调，AdamW，学习率 0.001，30 轮 | 随机初始化，Adam，学习率 0.0001，100 轮 |
| 损失与选模 | 框、掩膜、分类和 DFL 损失，按验证集框与掩膜综合评分选权重 | 有效像素的 BCE 与 soft Dice 损失等权相加，按最低验证损失选权重 |
| 单图推理 | 默认用 0.25 筛选候选块，再按框去重。保存合并掩膜、叠加图和实例信息 | 默认用 0.50 筛选像素。保存概率图、黑白掩膜和叠加图，可选 3 × 3 开运算去噪 |

1. **用同一份标注。** 先逐块描多边形，再按原图尺寸把所有多边形内部涂白、背景涂黑，生成 U-Net 标签。保留原始轮廓，方便区分相邻的荧光块。
2. **用同一批人。** 让 YOLO 的 `person_id` 与 U-Net 的 `patient_id` 一一对应，按 `image_id` 复用同一份训练、验证和测试分组。两个脚本的分组算法和默认随机种子不同，仅设置相同比例无法保证测试人员相同。
3. **按同一标准评分。** 在验证集上分别选好阈值，再用独立测试集评估。在原图尺寸下，将两边的黑白图与同一份人工标注比较。YOLO 的多个掩膜先合并，重叠像素只算一次。

| 建议共同报告的指标 | YOLO 的 `scores.json` | U-Net 的 `report.json` |
|---|---|---|
| 有荧光的照片上，预测区域与标注的平均重合程度（Dice，越高越好） | `overall.positive_mean_dice` | `metrics.raw.positive_image_macro.dice.mean` |
| 无荧光的照片中，出现误报的照片比例（越低越好） | `overall.negative_image_fp_rate` | `metrics.raw.negative_image_macro.negative_any_fp.mean` |

若验证集选用了开运算，读取 U-Net 的 `metrics.opening3` 下的同名指标。比较 IoU 时要统一计算方式，当前 YOLO 的微平均先汇总像素，U-Net 的阳性图平均值先逐图计算。另建议单独检查小块漏检和红牙龈误报。

</details>

## 数据流图

图中展示的是 **E2**。主干逐像素预测荧光概率，红通道分支生成门控权重。两者相乘后，程序将概率图还原到原图尺寸，再按阈值生成黑白掩膜。训练入口默认使用 **E0**，要运行图中的模型，请指定 `--config configs/e2.json`。

![改进 U-Net E2 从二值掩膜标注与训练到编码解码、红通道门控和像素分割的数据流图](docs/unet.png)

[查看高清原图](docs/unet.png) · [查看 SVG 矢量图](docs/unet.svg) · [对照 YOLOv8n-seg 数据流图](https://github.com/Akeeeh/tooth-fluorescence-yolo#数据流图)

<details>
<summary>展开查看人员划分与独立评估流程</summary>

```mermaid
flowchart LR
    D[RGB 原图与人工掩膜] --> S[按人员划分]
    S --> T[训练集]
    S --> V[验证集]
    S --> H[独立测试集]
    T --> M[训练 U-Net]
    M --> C[候选权重]
    C --> P[选择模型和推理设置]
    V --> P
    P --> E[最终评估]
    H --> E
    E --> R[原图掩膜与逐人指标]
```

</details>

## 环境与第一次运行

### 无数据集也能运行

仓库已公开，可直接克隆。以下命令从仓库根目录执行，建议使用 Python 3.12。

```bash
git clone https://github.com/Akeeeh/tooth-fluorescence-unet.git
cd tooth-fluorescence-unet
python -m venv .venv
```

在 Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`，在 Linux 或 macOS 执行 `source .venv/bin/activate`。激活后运行以下命令。

```bash
python -m pip install -r requirements.txt
python train.py --smoke --output outputs/my_first_smoke
```

成功时终端显示 `PASS: synthetic workflow complete`，并生成 `outputs/my_first_smoke/summary.json`。要单独检查网络和梯度，可运行以下命令。

```bash
python -m unittest discover -s tests -v
python check_network.py --experiment E2 --sizes 256 512 --device cpu --report outputs/network.json
```

合成检查输出必须是新的空目录。重复运行时更换目录名。`outputs/*smoke*` 内的权重只来自人工生成的色块，不能用于实际识别。

<details>
<summary>展开实验配置、数据准备、训练与评估说明</summary>

## 从哪里开始

1. 没有照片时，先运行下面的 `--smoke`，确认工程能够前向、反向、短训、保存、恢复和预测。
2. 有照片后，为每张图准备同尺寸的人工标签和人员信息，填写 CSV。
3. 按人员分组，检查 256/512 缩放后的目标保留情况，先训练 E0。
4. 保持划分、输入尺寸、训练预算与种子一致，再训练 E1、E2；只在验证集选择方案。
5. 固定模型、阈值和后处理后运行独立测试。

本阶段只分割可见荧光。逐牙编号、牙面覆盖率、R/B 分析和 P 指数留待后续研究。当前不支持忽略部分像素，遇到不确定边界请先复核。

## 已实现的网络

| 实验 | 编码器与解码器 | 注意力 | R 分支 |
|---|---|---|---|
| E0 | 五尺度 U-Net，通道 16/32/64/128/256 | 无 | 无 |
| E1 | 同 E0 | 浅两层 CBAM 空间；深两层与瓶颈 SE 通道 | 无 |
| E2 | 同 E0 | 同 E1 | R 通道 3×3 卷积 + Sigmoid，与主干概率相乘 |
| E1b | 同 E0 | 深层改为 CBAM 式平均池化 + 最大池化通道分支 | 无 |

每个编码/解码块含三个 3×3 卷积 + ReLU，无 BN；编码器四次最大池化。注意力作用于跳跃特征与瓶颈，下采样路径使用未加权编码特征。解码采用双线性上采样、拼接、三卷积块。输入支持 256、512 及边长至少 16 的其他尺寸；训练入口统一等比例补边到配置尺寸。

详细结构与假设见 [NETWORK.md](NETWORK.md)。主要代码为 [model.py](fluorescence/model.py)。

### GPU 环境预检

云环境建议使用 Python 3.10–3.12，先按服务器驱动安装合适的 PyTorch GPU 版本，再安装 [requirements.txt](requirements.txt) 的其余依赖。版本范围是兼容目标，不代表已经逐版本测试。环境选定后保存实际版本：

```bash
python -m pip install -r requirements.txt
python -m pip freeze > environment.lock.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python train.py --smoke --output outputs/cloud_smoke
python check_network.py --experiment E2 --sizes 256 512 --device cuda --report outputs/gpu_network_check.json
nvidia-smi > driver.txt
```

以下命令中的 `python` 指已激活环境的解释器。GPU 训练前还应在云端实际运行 256/512 的前向反向检查；本机 CPU 通过不代表 CUDA 已通过。

## 准备图像、标签与清单

请使用去标识化的人员编号，把照片、掩膜、真实清单和 Labelme 标注保存在 `data/` 下。训练输出使用 `outputs/`，其中可能含本地路径、人员编号、图片与权重。两处均已加入 `.gitignore`。提交前仍应逐项检查。Labelme 多边形 JSON 需自行转换为灰度 PNG，当前项目没有转换脚本。

参考 [manifest.template.csv](manifest.template.csv)，示例路径和人员只是占位，须替换为自己的数据。

```text
data/
  images/p001_001.png
  masks/p001_001.png
  manifest.csv
```

`image`、`mask` 路径相对 CSV 所在文件夹。需要的列是 `image_id, patient_id, session_id, image, mask, label_version, split`。这些身份信息与标签版本必须真实填写；不能用 unknown 人员代替分组身份。其余采集字段尚不清楚时填写 `unknown`，不要猜测。

- 原图为 8 位 RGB，不自动增强、白平衡或改变方向。含未归一化 EXIF 方向的图会报错，应在标注前统一方向。原始拍摄文件另行留档。
- 标签为单通道 8 位灰度 PNG（Pillow 模式 L），只接受 0 背景、255 目标荧光。与原图宽高和坐标严格一致。
- 阴性图也必须有全 0 标签，不能用缺失标签表示阴性。不接受 0/1、RGB 彩色标签、调色板标签或 ignore 像素。
- 相同人员所有日期、设备、刷牙前后与裁块必须放在同一集合。代码检查人员、原图路径、父图关联；文件检查还会拦截跨集合完全相同的 RGB 像素。近重复图和填错的人员仍需人工检查。
- `scene` 可填写 `negative`、`low_fluorescence`、`red_gum` 等预先约定的场景，评估会按该列汇总。多种困难条件同时存在时可使用预先约定的组合值。
- 派生裁图需要 `parent_image_id, crop_x, crop_y, crop_width, crop_height`，并保留原图记录。本版不会自动裁块，也不会把多个裁块重新拼成整图；预测输出对应输入裁图坐标。

未划分时把 `split` 留空，然后按人生成约 70/15/15 的划分：

```bash
python prepare_data.py split --manifest data/manifest.csv --output data/manifest_split.csv --seed 2022
python prepare_data.py validate --manifest data/manifest_split.csv --report outputs/data_check.json
python prepare_data.py sizes --manifest data/manifest_split.csv --output outputs/size_check
```

划分工具按独立人数随机分配，不自动平衡阴性和牙龈干扰；小样本时比例会因取整偏离。3 人仅是程序能分三组的下限，不能保证评估可靠。检查分组与场景后锁定测试组；已有 split 的清单会拒绝重新划分。少量人员的分组交叉验证暂未提供自动生成工具。

`validate` 检查全部标签的数据完整性，包括测试集；它不用于模型选择。训练只加载 train/val 图像和标签。`sizes` 仅使用 train，输出 256/512 图像/标签预览和目标面积变化；它会标记“整张图的目标全部消失”，不能自动发现每个微小连通区域消失，仍要查看预览。

## 训练与恢复

**先跑两轮 E0。** 如果 `size_comparison.csv` 中出现 `entire_target_lost=True`，先核对丢失的标注与尺寸。查看训练和验证标签，确认缩放后仍有前景。训练入口只检查缩放前的阳性数量。

```bash
python train.py --config configs/e0.json --manifest data/manifest_split.csv --epochs 2 --device cpu --output outputs/e0_trial
```

以下示例采用默认尺寸和独立输出目录。若改用 256，请在所有对照训练及恢复命令里加 `--input-size 256`。

默认配置为候选起点：512 输入、100 轮、batch=4、Adam、学习率 1e-4、等权 BCE + soft Dice。512 尚未用真实采集图确认；先检查目标保留情况，必要时用 `--input-size 256`。批量大小需在配置中按实际显存调整。

```bash
python train.py --config configs/e0.json --manifest data/manifest_split.csv --output outputs/e0 --device cuda
python train.py --config configs/e1.json --manifest data/manifest_split.csv --output outputs/e1 --device cuda
python train.py --config configs/e2.json --manifest data/manifest_split.csv --output outputs/e2 --device cuda
python train.py --config configs/e1b.json --manifest data/manifest_split.csv --output outputs/e1b --device cuda
```

没有 GPU 时改为 `--device cpu`；默认 `auto` 有 CUDA 就使用 CUDA。先以 `--epochs 2` 做真实数据小规模试跑，再进行完整实验；另需对少量人工复核真实图做过拟合检查。`--smoke` 不能代替这个步骤。

训练仅做图像和标签同步水平翻转。RGB 除以 255；图像双线性缩放、标签最近邻缩放、居中补边。损失按每张图有效像素归一化，补边对 BCE 和 Dice 均无贡献。阴性图参与训练，soft Dice 的平滑项为 1e-6；评估指标则不添加平滑项。

验证损失严格更低时保存 `best.pt`；连续三轮未改善后学习率减半，最低 1e-7。每轮保存 `last.pt`，包含网络、Adam 状态、轮次、学习率与未改善计数。每轮的种子由基础种子加轮次确定，可从已完成的轮次边界恢复。中断在一轮中间时，从上一完整轮继续。

```bash
python train.py --config configs/e0.json --manifest data/manifest_split.csv --resume outputs/e0/last.pt --epochs 150 --output outputs/e0_resumed --device cuda
```

恢复时除总轮数外配置必须保持一致，图像、标签、人员划分与版本指纹也必须匹配。原训练使用 `--input-size 256` 时，恢复也要带这个参数。恢复 last.pt 时保留同目录 best.pt；使用新输出目录保留原记录。跨设备、PyTorch 版本的逐位复现不作保证。

每个训练目录包含：

- `best.pt` / `last.pt`：最佳验证权重 / 最近完整轮次。
- `history.csv`：训练损失、验证损失、学习率和每轮耗时。
- `config.json` / `environment.json`：最终配置、Python/PyTorch/CUDA、设备与显存信息。
- `manifest.snapshot.csv` / `data_inventory.json`：清单、人员/标签版本、图像与标签 SHA256。
- `source_hashes.json` / `train.source.py`：源文件指纹与训练入口快照；完整源码请连同本目录一并归档。

## 验证、独立测试与识别

以下以 E2 为例。先确认验证集与训练时的 `manifest.snapshot.csv` 包含相同的验证图片编号，再评估完整验证集。起始阈值为 0.5。

```bash
python evaluate.py --checkpoint outputs/e2/best.pt --manifest data/manifest_split.csv --split val --threshold 0.5 --output outputs/e2_val
```

如需比较阈值，为每个验证候选使用不同输出目录。添加 `--opening` 可以评估 3×3 开运算，同时保留原预测。开运算可能删掉小目标，只依据验证结果决定是否采用。没有自动阈值搜索。

选定验证候选后，存档模型与对应的 `settings.json`，再执行测试。程序会核对权重 SHA256，拒绝在测试命令里覆盖阈值或开运算。文件里的阈值仍可被手工改动，测试前应与验证报告核对。详见[已知问题](VERIFICATION.md)。

```bash
python evaluate.py --checkpoint outputs/e2/best.pt --manifest data/manifest_split.csv --split test --settings outputs/e2_val/settings.json --output outputs/e2_test
python predict.py --checkpoint outputs/e2/best.pt --input data/images/p001_001.png --settings outputs/e2_val/settings.json --output outputs/prediction
```

`predict --input` 也接受一个图片目录，非递归读取。未传 settings 时使用权重配置中的起始阈值、不做开运算。输出概率先去补边再双线性还原到原图，最后阈值化；不把补边计入指标。

评估输出：

- `report.json`：阳性图 Dice/IoU/precision/recall、每项有效样本数、阴性误检面积比例/任一误检图比例、双方为空数量、按人等权均值、场景分层。
- `per_image.csv` / `per_patient.json`：逐图与逐人记录；NA 在 JSON 为 null，在 CSV 为空。
- `*_probability.npy`：原图尺寸浮点概率；`*_raw_mask.png`：0/255 掩膜。
- `*_overlay.png`：评估叠加图绿色 TP、红色 FP、青色 FN；单纯预测为紫红色目标覆盖。
- `geometry.json`：文件编号与 image_id 的对应，原图/缩放尺寸、补边和实际缩放比例。

真值阳性但预测空：Dice/IoU/Recall=0，Precision=NA。真值阴性不混入阳性 Dice/IoU 均值；双方均空单列。按人汇总先计算该人逐图均值，再对人员等权平均，每项 NA 单独排除。未定义的指标不会被假设为 1。

## 文件导航

```text
configs/                E0/E1/E2/E1b 配置
fluorescence/model.py   五尺度网络、注意力、R 分支、有效区域损失
fluorescence/data.py    标签契约、人员泄漏检查、补边与坐标还原
fluorescence/metrics.py 阳性/阴性指标、按人汇总、开运算、叠加图
fluorescence/runtime.py 配置、种子、设备、检查点与文件输出
prepare_data.py         数据检查、人员划分、256/512 比较
train.py                训练、恢复、--smoke 入口
evaluate.py             验证和独立测试
predict.py              单图/目录识别
smoke.py                合成数据端到端验证
check_network.py        在指定 CPU/GPU 检查尺寸、前向反向和梯度
tests/test_core.py      结构、梯度、数据和指标边界检查
VERIFICATION.md         本次实际检查结果与尚未验证事项
```

## 依据与限制

实验依据整理自项目的多牙方案 v3、实验方案网页和数据流图。详见[实验方案与依据](AGENT_README.md)。当前代码是独立的工程复现候选，注意力位置、R 分支融合和损失配方仍待实验验证。请勿把合成数据运行结果作为识别成绩或诊断依据。

</details>

## 项目系列

[AI 护牙精灵](https://github.com/Akeeeh/ai-tooth-protection-elf)提供 Flutter 与 HTML 演示界面；[U-Net](https://github.com/Akeeeh/tooth-fluorescence-unet) 与 [YOLO](https://github.com/Akeeeh/tooth-fluorescence-yolo)分别探索语义分割和实例分割。三个项目独立运行，模型尚未接入应用。对照实验应统一人员划分，并在原图尺寸比较前景掩膜。

## 许可与使用范围

仓库公开提供源码查看，尚未设置本项目的代码许可证；依赖及第三方内容遵循各自许可。仓库不提供真实照片、个人清单或训练好的识别权重。合成流程检查不能替代真实数据效果验证。

---

主页整理：2026-12-17。此次仅调整文档与导航，原实验配置和验证记录保留。

# 无人机视角道路交通流量分析系统（UAV Traffic Analytics）

基于开源目标检测框架 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 开发的无人机航拍道路交通流量分析应用。项目在无人机航拍数据集 **VisDrone2019-DET** 上完成了 `YOLO26n` 垂直场景微调，并完全脱离框架内置 `solutions` 脚本，自主实现了**方向越线计数**、**区域滞留事件与带框取证抓拍**、**区域间起讫点流向统计（OD 矩阵与平均通行时间）**三大业务模块，同时提供命令行批处理与轻量级 Web 交互界面。

---

## 效果展示

### 1. 微调前后同帧对比（十字路口悬停航拍，第 70 帧）

![微调前后对比](assets/showcase/compare_coco_vs_finetuned.jpg)

未微调的 COCO 通用权重在高空俯拍场景下大量漏检（仅检出 9 个目标，计数线接近全零）；微调后的 `yolo26n-visdrone.pt` 在同一帧精准锁定 44 个交通目标（细分为 `car`、`van`、`truck`、`motor` 等类别）。

### 2. 三大自研功能同屏实景（第 104 帧）

![三大功能同屏演示](assets/showcase/demo_three_features.jpg)

画面同屏实时呈现**双向越线计数**（`N: north->south`、`S: south->north`）、**区域滞留带框抓拍告警**（`Dwell in east_arm`）与**区域间 OD 流向识别**（`Flow north_arm->south_arm`），左上角 HUD 汇总帧率、追踪目标数、四线双向计数、滞留事件数与完整 OD 流向数。

### 3. 网页交互工作台统计结果

![网页端统计结果](assets/showcase/web_ui_results.png)

### 4. 完整标注演示视频

点击查看或下载 H.264 编码完整演示视频（146 帧，30 FPS，2.00 MB）：[assets/showcase/demo_result.mp4](assets/showcase/demo_result.mp4)

---

## 核心功能与原开源项目的区分

本项目仅使用 `ultralytics` 提供的底层模型训练、检测推理与 `model.track()` 目标追踪能力，**未调用 `ultralytics.solutions` 目录下的任何现成应用脚本**。自主扩展模块与官方脚本的实质区分如下：

| 模块 | 官方 `ultralytics.solutions` | 本项目自主实现 |
| :--- | :--- | :--- |
| **区域间流向统计（首要创新）** | 无此功能 | 跨多区域关联同一 `track_id` 经过序列，统计各入口到出口的车辆数与平均通行时间（OD 矩阵），并单独区分不完整轨迹 |
| **区域滞留事件与取证** | `ParkingManagement` 仅统计单帧静态车位占用数 | 基于视频逻辑时间 `frame_idx / fps` 累计 ID 连续驻留时长，支持丢帧容忍与超限重置，超时自动触发事件并保存带框告警截图 |
| **加固型双向越线计数** | `ObjectCounter` 使用框几何中心单次判交与永久锁 | 采用检测框底边接地中点、有向侧状态机（防点落线漏计/双计）、上次观测位置恢复遮挡跳帧、最小存活帧过滤与离开距离滞回解锁 |

---

## 实验实测结果汇总

### 实验一：微调前后检测精度对比（`imgsz=960`，6 类同口径对齐）

在 VisDrone 验证集（548 张图）上将共有 6 类（`person`、`bicycle`、`car`、`motorcycle`、`bus`、`truck`）映射到统一标签口径下对比：

| 模型 | 评估口径 | Precision | Recall | mAP50 | mAP50-95 | `car` mAP50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo26n.pt`（COCO 预训练基线） | 6 类对齐 | 0.3969 | 0.2475 | 0.2300 | 0.1357 | 0.5490 |
| `yolo26n-visdrone.pt`（VisDrone 微调 24 轮） | **6 类对齐** | **0.5638** | **0.4286** | **0.4448 (+21.48%)** | **0.2620 (+12.63%)** | **0.8042** |
| `yolo26n-visdrone.pt`（VisDrone 微调 24 轮） | 完整 10 类 | 0.4969 | 0.3827 | 0.3777 | 0.2211 | 0.7857 |

### 实验二：五档推理策略对比（VisDrone 10 类验证集，CPU 单帧测速）

| 推理方式 | 输入尺寸 | 切片 (`tile`) | mAP50 | mAP50-95 | 单帧总耗时 (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `full640` | 640 | 否 | 0.2874 | 0.1632 | 34.60 ms |
| `full960` | 960 | 否 | 0.3777 | 0.2211 | 56.61 ms |
| **`full1280`（默认推荐）** | **1280** | **否** | **0.4260** | **0.2549** | **81.67 ms** |
| `full1920` | 1920 | 否 | 0.4434 | 0.2628 | 177.77 ms |
| `tile640`（官方切片） | 640 | 是 | 0.4033 | 0.2408 | 190.07 ms |

实测表明，在 1080p 航拍验证集上整图 `1280` 精度高于官方切片 `tile640`（+2.27% mAP50）且速度快 **2.33 倍**，是精度与速度的综合最优点。

### 实验三与置信度消融：十字路口演示片段评估（146 帧，对照官方 MOT 真值）

- **参数消融优化**：通过 `conf = 0.10 ~ 0.50` 八档网格寻优，将置信度阈值由 `0.10` 优化至 **`0.40`** 并采用 `BoT-SORT`，追踪碎片 ID 总量下降 **65%**（最大 ID 由 545 降至 189），误检滞留由 17 条降至 13 条，越线总绝对误差降至 7（`W` 线双向与 `E` 线 `west->east` 达 0 误差）。
- **区域间流向（OD 矩阵）真值核对**：系统检出 **6 条完整流向**，与官方 MOT 人工真值 **6/6 完全一致（100% 匹配）**，各流向平均通行时间对照如下：
  - `north_arm -> south_arm`：系统 3 辆（均时 `1.76 s`） / 真值 3 辆（均时 `1.57 s`）
  - `north_arm -> west_arm`：系统 1 辆（均时 `1.33 s`） / 真值 1 辆（均时 `1.33 s`）
  - `south_arm -> north_arm`：系统 2 辆（均时 `3.17 s`） / 真值 2 辆（均时 `3.12 s`）

---

## 仓库目录结构

```text
├── configs/                # 应用与数据集配置文件（归一化坐标配置）
├── weights/                # 微调权重 yolo26n-visdrone.pt（5.5 MB，开箱即用）
├── assets/showcase/        # 效果展示图
├── src/
│   ├── config.py           # 配置加载与归一化坐标转换
│   ├── detector/           # 类别映射与 6 类对齐验证器（实验一）
│   ├── tracker/            # 基于 model.track() 的检测跟踪封装
│   ├── events/             # 几何计算、双向越线计数、区域滞留、OD 流向统计
│   ├── visualizer/         # 画面标注渲染与 H.264 视频导出
│   └── pipeline.py         # 视频分析主流水线
├── scripts/                # 数据准备、本地训练、真值统计与实验一至四脚本
├── notebooks/              # Kaggle 云端 GPU 训练笔记本
├── tests/                  # 核心几何与事件状态机单元测试（15 项全通过）
├── app.py                  # 命令行批处理入口
├── web.py                  # 轻量 Flask 网页交互入口
└── requirements.txt        # 依赖清单
```

---

## 快速开始

### 1. 环境安装（Windows / Python 3.12）

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. 运行单元测试

```bash
python -m pytest tests
```

### 3. 命令行运行

```bash
python app.py --config configs/demo.yaml --video <你的俯拍交通视频.mp4> --out outputs/demo_visdrone
```

输出目录自动生成 H.264 编码结果视频 `result.mp4`、事件明细表 `events.csv`、统计汇总 `stats.json` 以及带框滞留截图 `dwell/*.jpg`。

### 4. 网页交互工作台运行

```bash
python web.py
```

浏览器打开 `http://127.0.0.1:8501`，上传视频后可点击“预览首帧”检查或点击画面读取归一化坐标，再点击“开始分析”查看中文统计表、OD 流向矩阵、柱状图与在线视频回放。

### 5. 模型微调与实验复现

- 本地 CPU 复现训练：`python scripts/train_local.py`（`imgsz=960`，24 轮余弦退火微调）
- 云端 GPU 训练：导入 `notebooks/kaggle_train.ipynb` 至 Kaggle 开启 GPU 运行
- 实验复现脚本：
  - `scripts/exp1_finetune.py`（微调前后 6 类/10 类对比）
  - `scripts/exp2_inference.py`（五档推理策略对比）
  - `scripts/exp3_tracker.py`（ByteTrack vs BoT-SORT 对比）
  - `scripts/exp_conf_ablation.py`（置信度阈值消融优化）
  - `scripts/gt_crossings.py` & `scripts/exp4_manual_check.py`（真值核对与误差评估）

---

## 许可与致谢

- 上游检测框架 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 采用 **AGPL-3.0** 许可，本项目仅用于课程学习与研究展示，严格遵守上游开源许可要求。
- 训练与验证所用 **VisDrone2019-DET / MOT** 数据集由天津大学 AISKYEYE 团队发布，仅供非商业学术研究使用。

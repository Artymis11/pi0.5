# π0.5 · B601-RS 真机实验

一台六轴机械臂、一个夹爪、两路 RGB。三次实验分别改变**任务历史、物体种类、摆放位置**。下方封面可进入各实验，回放包含外拍、顶摄和腕摄。

| [01　Memory · 多色按键](Memory/) | [02　多物体泛化](多物体泛化/) | [03　蓝色纸巾](蓝色纸巾/) |
| :--- | :--- | :--- |
| [![机械臂接近粉键](实机回放/memory.jpg)](Memory/) | [![机械臂夹起红块](实机回放/objects.jpg)](多物体泛化/) | [![从右侧夹起蓝色纸巾](实机回放/tissue.jpg)](蓝色纸巾/) |
| **按过黄、绿、灰，怎么知道还剩粉色？** 对照 Transformer 的时间编码和 GRU 的文字指令切换。 | **红块掉到左边，还能再夹起来吗？** 毛绒玩具、纸巾、蓝色麻将、红块依次上桌。红块只在右边示教过，这次却在左边被重新夹起。 | **换三个起点，夹爪怎样调整？** 从右侧不同位置取同一包纸巾，对照一次推理如何接上前一段动作。 |
| [Transformer MEM](Memory/Transformer-MEM/) · [GRU 切 Prompt](Memory/GRU-Prompt/) · [回放 · 0:57](实机回放/memory.mp4) | [看回放 · 2:40](实机回放/objects.mp4)　[训练配置](多物体泛化/reports/four_objects_20261203/training_plan.json) | [看回放 · 0:49](实机回放/tissue.mp4)　[训练配置](蓝色纸巾/配置/任务.json) |

[三机位回放与时间说明](实机回放/)　·　[核心源码地图](公共源码/)　·　[离线检查](#不接机械臂也能核对什么)　·　[ACT 项目](https://github.com/Artymis11/ACT)

## 训练配置和实拍版本

| 项目 | 数据划分 | 实拍用的模型 | 需要区分的结果 |
| --- | --- | --- | --- |
| [Memory · 12 月 18 日实拍](Memory/Transformer-MEM/) | 95 训、24 留出、1 排除 | 冻结 8,810 步动作模型，配合 11,747 步记忆模型再微调 640 步 | 120 个留出上下文中，完整输入写对 118 次摘要。连续实机出现跨组残留。 |
| [多物体泛化](多物体泛化/) | 124 训、33 留出 | 10,000 步 | 计划 18,303 步，日志记录到 13,310。四类物体都参加过训练。实拍全程沿用毛绒玩具指令，红块第二次抓取的起点在示教范围外。 |
| [蓝色纸巾](蓝色纸巾/) | 25 训、5 留出 | 3,506 步 | 同一留出集综合排序首位是 2,300 步。3,506 步的六轴后缀平均误差更低，J1 反向修正较多。 |

三组训练都采用有效 batch 32。基础动作训练峰值学习率为 `5e-5`，Memory 的 640 步修复为 `4e-6`。动作训练、摘要更新和修复微调分别计数。每个目录保留自己的数据口径、归一化信息与当时的选型记录。

## 一段动作如何落到真机

```mermaid
flowchart LR
    A["顶摄 + 腕摄<br/>七轴状态和任务指令"] --> B["π0.5 策略<br/>50 步动作块"]
    M["Memory 专项<br/>历史与四色摘要"] -->|下一颜色| A
    B --> C["RTC 队列<br/>保留已承诺动作"]
    C --> D["关节与夹爪<br/>60 Hz 下发"]
    D -->|新的实测状态| A
```

从[蓝色纸巾的真实预测](蓝色纸巾/实机样例/动作块.json)看，50 步里有 11 步是前缀，剩余 39 步才是本次补出的动作。对照 [RTC 训练损失](公共源码/autodl/openpi_train_rtc.py)、[推理服务](公共源码/autodl/serve_openpi_trained_rtc_live.py) 和 [本地队列](公共源码/scripts/openpi_live_rtc_queue.py)，可以追到每一段的处理位置。

| 想查什么 | 入口 |
| --- | --- |
| 正式示教怎么筛，复位休息怎么剔除 | [数据转换](公共源码/scripts/convert_sensecraft_v3_openpi.py) · [四物体按集划分](多物体泛化/evidence/episodes.csv) · [纸巾分段](蓝色纸巾/证据/分段.csv) |
| 怎么训练和选模型 | [Transformer MEM](Memory/Transformer-MEM/train/) · [GRU](Memory/GRU-Prompt/train/) · [四物体训练入口](多物体泛化/reports/four_objects_20261203/recipe.py) · [纸巾训练入口](蓝色纸巾/源码/train.py) |
| 怎么接入真实硬件 | [真机入口](公共源码/scripts/run_pi05_native_sensecraft.py) · [推理桥接](公共源码/scripts/openpi_act_bridge.py) · [MEM 客户端](Memory/Transformer-MEM/inference/client/) · [GRU 换指令](Memory/GRU-Prompt/inference/button_sequence.py) |
| 怎么查失败 | [跨组写错的摘要](Memory/Transformer-MEM/evidence/real_session.json) · [换物实机记录](多物体泛化/evidence/trial.json) · [纸巾回位记录](蓝色纸巾/证据/真机摘要.json) |

## 不接机械臂也能核对什么

在仓库根目录用 Python 3.11 或 3.12 运行。输入、依赖和每项检查的含义见各实验 README。

```bash
python -B Memory/Transformer-MEM/verify.py
python -B Memory/GRU-Prompt/verify.py
python -B 多物体泛化/verify.py
python -B 蓝色纸巾/源码/check_bundle.py
```

本仓库提供任务源码、示例、配置、训练曲线、留出记录与经过展示调色的静音回放。没有附带基础模型、训练权重、原始示教全集、设备标定、个人路径或登录凭据。**回放中的第三视角只用于观察。** 手机外拍经过剪辑和变速，不能据此计算控制延迟或总体成功率。

[OpenPI 固定版本](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) · [Memory 来源与改动](Memory/Transformer-MEM/THIRD_PARTY.md) · [环境及运行边界](公共源码/)

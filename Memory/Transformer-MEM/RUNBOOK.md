# 复核与运行依赖

[返回四键实验](README.md) · [完整训练参数](training_config.json) · [按文件追溯](evidence/source_index.json)

## 可独立运行的检查

在 `Memory/Transformer-MEM` 目录使用 Python 3.12、标准库运行。

```sh
python -B verify.py
```

脚本重新生成高层监督，检查 119 条示教的训练与留出是否互斥，校验动作与记忆的清单关系，并从 [逐步回放](evidence/replay_steps.json) 重算 24 次摘要结果。模型清单中只有文件名、形状和散列，检查通过不意味着外部权重已经到位。

[客户端回归](inference/client/check_raw.py) 额外需要 NumPy、Pillow、msgpack 和 websockets。将 `model` 加入 `PYTHONPATH` 后运行 `python -B inference/client/check_raw.py`。它用模拟交接遍历 16 种旧摘要 × 16 种新摘要 × 4 种选择，验证客户端原样接收合法决策，并拒绝过期或已取消的交接。

## 项目结构

| 目录 | 保留内容 |
|---|---|
| [data](data/) | 阶段审查、转换、峰值定位、双摄缓存、监督组合、灰绿配对 |
| [model](model/) | 任务词表、时间注意力、状态与意图投影、文字解码、RTC 接口 |
| [train](train/) | 独立单键训练、主训练、BF16 恢复、640 步修复及验证 |
| [inference](inference/) | 历史打包、决策端、冻结动作端、实时队列接口和回位交接 |
| [evidence](evidence/) | 脱敏拆分索引、样例、训练轨迹、对照实验和决策记录 |

## 数据链路

1. 原项目用 [buttons.py](data/buttons.py) 的 `review` 模式分别指定 `--pink --gray --yellow --green` 四个 SenseCraft 数据集。按录制 ID 回溯每个 `collection_phase.jsonl`，核对正式段帧数、相机与关节数据。[audit_press.py](data/audit_press.py) 生成峰值候选。人工复核并填写 `review/events.json` 的 `peak_reach_frame` 与 `quality_ok` 后才进入 `build`。不自动把接近判为按键成功。
2. `buttons.py build` 合并已核对的原始正式段。`buttons.py norm` 以 [固定版本的归一化代码](data/openpi_sources/normalize.py) 仅统计训练集。单键模型使用训练时的 [norm_stats.json](train/action_8810/norm_stats.json)，[部署版本](model/norm.json) 的 JSON 数值相同，原始字节格式不同。
3. 指定 `MEM_DATA` 为转换后包含 `conversion_manifest.json` 和 `local/` 的根目录，`MEM_META` 为单独的派生目录。依次运行 [prepare.py](data/prepare.py)、[pairs.py](data/pairs.py) 和 [build_fork.py](data/build_fork.py)。`prepare.py` 中的小尺寸前摄裁剪是早期实验的旁路产物，实际训练使用 [cache.py](data/cache.py) 从双摄原视频生成的 RGB224 缓存。后者需要独立可写的 `CACHE`。
4. [训练装载器](train/data_mem.py) 使用 `*_fixed.jsonl`，与早期数据转换时输出的 `*_memory.jsonl` 分开。首帧历史不足时重复段首，动作不足时重复段尾。训练阶段的监督分布由已完成集合生成，推理不调用监督函数。

这里附有 [脱敏的索引](evidence/split.json)，可以重做监督组合，不能代替原始视频、动作或机器上的完整数据清单。

## 训练条件和依赖

依赖原项目固定的 OpenPI 版本 `215abfb217dbac7d5f1273282331b9b1866c0479`。训练需要对应的 JAX、Flax、Optax、SentencePiece、PyArrow、PyAV、Pillow、NumPy、ml_dtypes 及 zstandard。各训练阶段在独立进程中运行，当前目录为该阶段目录。将 `model`、`train` 和仓库根目录下的 `公共源码/autodl` 的绝对路径加入 `PYTHONPATH`。阶段目录的 `network.py`、`steps.py` 必须优先加载。

- **冻结动作模型**　[train.sh](train/action_8810/train.sh) 提取原始训练参数。外部需要固定版本 OpenPI、已应用 RTC 与保存时点补丁的独立工作副本，以及 `pi05_base`、数据集、统计量和独立输出目录。针对 8,810 步运行的 [快照选择差异](train/action_8810/button_snapshots.patch) 只应用到该任务的公共代码副本。打开自动存档前核对候选为 1,000、4,000、8,810。开环对照依次使用 [frames.py](train/action_8810/frames.py)、[run.py](train/action_8810/run.py)、[score.py](train/action_8810/score.py)，其中采样器由原版本 `verify_trained_openpi` 提供。
- **MEM 主体**　[plan_c](train/plan_c/) 从 `BASE` 指向的 `pi05_base` 目录加载初始参数，新增状态与意图投影。指定 `TOKENIZER`、`MEM_META`、`CACHE`、`SHARED`、`MEM_SNAPSHOTS`、`DEADLINE` 和 `OPENPI_WEIGHTS_ONLY_INTERIM=1`。截止时间使用 Unix 秒。训练时的资源守护由外部平台独立负责。
- **第 2,000 步恢复**　[resume_2000](train/resume_2000/) 需要 `MEM_PRIOR_RUN` 下的 1,000 步随机数状态、原先的两档独立快照和对应留出记录。复用 [本地状态存取](train/stateio.py) 替代原训练作业的跨机器存储调度。原始随机数回放、AdamW 重置和短预热保留。这里不是对历史存储系统的完整镜像。
- **640 步修复**　[repair_640](train/repair_640/) 分别通过 `MEM_MASTER_11747`、`MEM_REPAIR_SLOTS` 指定外部全精度参数与独立存储目录。[storage.py](train/repair_640/storage.py) 检查原始状态清单并分配保存位置。训练调用 [train_mem.py](train/repair_640/train_mem.py)，对照评估还需要外部灰键诊断集和进度文件。保留原档 SHA-256 约束，新训练不能沿用原档身份。

## 部署接口

[主服务](inference/live_backend.py) 在冻结动作进程里加载 8,810 步权重，通过独立 Python 子进程隔离 [MEM 决策服务](inference/server/policy.py) 的 OpenPI 改动。历史通过本机进程间通信传递。客户端多保留的五对图像按 PNG 无损编码，连同当前帧和状态送入决策端。动作策略使用当前帧、状态、单次决策对应的颜色向量，以及已承诺的 RTC 动作前缀。

| 依赖 | 约定 |
|---|---|
| 8,810 步冻结模型 | `MEM_ACTION_ROOT` 下的 `input/norm_stats.json` 和已验证快照。原训练记录目录由 `MEM_RECORDED_CHECKPOINT_ROOT` 指定。相关 OpenPI 配置需启用训练期 RTC，最大延迟 24 步 |
| 640 步决策模型 | `MEM_WEIGHTS_640` 指向与 [源清单](inference/server/source640.json) 对应的 55 个外部张量。原版本、归一化和分词器校验保留 |
| 接口映射 | [fit_bridge.py](inference/fit_bridge.py) 只把复算候选写至 `MEM_META`。原部署所需的 `mapping.npz` 不入库。映射沿用早期同词表实验的元数据标记，实际高层身份以 [成对清单](inference/identity_pair.json) 的 `planner` 为准 |
| 开始前自检 | [make_holdout.py](inference/make_holdout.py) 根据私有示教准备留出片段。历史校验值保留。重建压缩包可能因浮点环境或封装差异得到不同散列，不能直接覆盖原始身份 |
| 本机控制 | [入口](inference/client/run_pi05_native_sensecraft.py) 依赖独立 SenseCraft 运行时、校准、ACT 控制基础设施、`PI05_PROJECT`、`ACT_PROJECT`、`MEM_CONTRACT_METADATA`、`MEM_ACTION_SNAPSHOTS` 及仓库根目录下的 `公共源码/scripts`。运行配置、连接资料、端口与现场校准未打包 |

公开版本把控制器运行环境标识、数据位置和通道别名改为外部配置。客户端读取 `MEM_SENSECRAFT_BACKEND`、`MEM_SENSECRAFT_RUNTIME`、`MEM_SENSECRAFT_DATA`、`MEM_ACT_CHANNEL` 和 `MEM_VENDOR_CHANNEL`。两个通道名应对应同一个已标定的适配器。服务和转发端口由调用方提供。

[历史清单](inference/identity_pair.json) 指向原部署包。[发布版校验](inference/server/release.sha256) 对应本次重排后的服务端源码及外部留出文件。模型文件和连接环境均未包含，归档版只做离线检查，未重跑完整训练或执行真机部署。


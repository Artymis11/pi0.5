# 第三方源码与本实验改动

[返回实验](README.md) · [Apache License 2.0 原文](model/LICENSE)

本目录使用 [Physical Intelligence 的 OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) 的固定版本。以下源码沿用 Apache License 2.0。`gemma.py` 和 `siglip.py` 保留 Big Vision Authors 的原版权说明。

| 随附文件 | 上游位置 | 本实验的改动 |
|---|---|---|
| [gemma.py](model/openpi_mem/gemma.py) | `src/openpi/models/gemma.py` | 复用词嵌入表解码摘要 |
| [model.py](model/openpi_mem/model.py) | `src/openpi/models/model.py` | 在观察中传递历史、意图与旧摘要 |
| [pi0.py](model/openpi_mem/pi0.py) | `src/openpi/models/pi0.py` | 按双摄历史组织输入，投影状态与意图 |
| [pi0_config.py](model/openpi_mem/pi0_config.py) | `src/openpi/models/pi0_config.py` | 增加记忆状态 token 的配置 |
| [siglip.py](model/openpi_mem/siglip.py) | `src/openpi/models/siglip.py` | 每第四层加入因果时间注意力 |
| [image_tools.py](model/image_tools.py) | `packages/openpi-client/src/openpi_client/image_tools.py` | 沿用实验所用的图像等比缩放和填充实现 |
| [normalize.py](data/openpi_sources/normalize.py) | `src/openpi/shared/normalize.py` | 沿用训练使用的统计实现 |

模型目录中五个文件新增了来源与修改说明。源文件散列见 [原始索引](evidence/source_index.json)，发布文件散列见 [服务代码清单](inference/server/release.sha256)。本目录没有分发 OpenPI 模型权重、分词器文件、相机驱动、机械臂厂商 SDK 或 SenseCraft 运行时。

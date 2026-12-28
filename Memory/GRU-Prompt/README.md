# GRU · 每次回位后切换 Prompt

[← Memory 对照](../)　·　[训练和回放](train/)　·　[实机记录](evidence/)　·　[离线核验](verify.py)

**2026 年 12 月 15 日，B601-RS。** 第一段发给 π0.5 的是 `Press the gray button and return home.`。等机械臂走到灰色附近、撤回并验位，第二段才换成 `Press the green button and return home.`。这一整次会话共 7 段指令，颜色切换了 6 次。

```mermaid
flowchart LR
    A["顶摄三帧取均值"] --> B["GRU<br/>64 维隐藏状态"]
    B --> C["四个剩余颜色分数<br/>一个 STOP 分数"]
    C --> D["与本组进度核对"]
    D -->|"还有候选"| E["随机选色<br/>替换文字 Prompt"]
    E --> F["π0.5 · 8810 步<br/>接近、下压、回位"]
    F -->|"验位通过"| A
    D -->|"剩余为空"| G["结束本组"]
```

## 从灰到绿，谁做了决定？

[第一段记录](evidence/gru_session.json)的 GRU 输出如下。颜色分数表示该色是否仍可选，各项独立计算，所以不需要加起来等于 1。

| 粉 | 灰 | 黄 | 绿 | STOP |
| ---: | ---: | ---: | ---: | ---: |
| 0.998342 | **0.002081** | 0.994309 | 0.999169 | 0.001172 |

程序核对剩余集合为粉、黄、绿，再从中随机抽到绿。开局时隐藏状态清零，第一色直接从候选中抽取。跨组时只在新组第一次抽取时排除上一组的末色。

| 环节 | 代码和关键函数 |
|---|---|
| 训练 | [visual_memory.py](train/visual_memory.py) 将三帧平均图编码为 16 维，再交给 GRU 更新隐藏状态。500 步训练只更新这套小网络。 |
| 取帧与更新 | [button_sequence.py](inference/button_sequence.py) 的 `observe` 用 J2 峰值定位三帧，`after_return` 在验位后计算四个颜色和 STOP 的分数。 |
| 核验与抽取 | 分数须落在 ≤ 0.2 或 ≥ 0.8，并与程序记录的剩余集合及停止条件一致。通过后 `choose` 抽颜色，`start` 返回完整指令。 |
| 切换 | [inference_trials.py](inference/learned_return/inference_trials.py) 设置 `config.task`，更新任务文本并重建本段通信。[桥接器](inference/openpi_act_bridge.py) 核对训练用的四句指令并替换 `transport.prompt`。 |
| 执行 | [客户端](inference/run_pi05_native_sensecraft.py) 和[服务端](inference/serve_openpi_trained_rtc_live.py) 复用[单键 8,810 步模型](../Transformer-MEM/train/action_8810/)。同一次靠近与撤回期间指令保持不变。 |

## 哪些结果可以复核？

- **离线留出**　24 条片段按每组四色组合出 144 个顺序。完整历史下最后一色选对 144 次，只给第三次到达的画面时为 48 次。[训练记录](train/memory_result.json) · [只换首色的对照](train/paired_replay.json)
- **真机**　第一组灰 → 绿 → 粉 → 黄。第二组灰、绿通过回位和 GRU 核验，黄键指令已经发出，操作者随后结束。没有独立的开关触发记录。[逐段核对](evidence/)

从仓库根目录运行 `python -B Memory/GRU-Prompt/verify.py`。脚本使用标准库检查归档、指令表、剩余集合、两版动作模型指纹及回放结果，不加载权重。原始视频与权重另存，无法仅凭本仓库重新执行完整的训练和真机过程。

<details>
<summary>部署依赖与发布版调整</summary>

[训练说明](train/)列出数据路径及转换办法。训练后的 `gru.npz` 放在 `inference/button_sequence.py` 同级。发布版补写了[导出器](train/export_gru.py)，用留存的训练文件核对了部署包中 12 个数组，类型和数值逐项一致。权重文件未发布。

[源码指纹](inference/source_index.json)保留原版与公开副本的对应关系。部署还需要[公共源码](../../公共源码/)、SenseCraft 运行时、校准、通信配置和本地项目目录。机器标识和相关路径改由 `PI05_PROJECT`、`ACT_PROJECT`、`MEM_DATA`、`MEM_SENSECRAFT_BACKEND`、`MEM_SENSECRAFT_RUNTIME`、`MEM_SENSECRAFT_DATA`、`MEM_ACT_CHANNEL`、`MEM_VENDOR_CHANNEL`、`MEM_ACTION_SNAPSHOTS`、`MEM_CONTRACT_METADATA` 等环境变量提供，服务端口显式传入。

[分组回放](inference/check_group_replay.py) 依赖 `GRU_REPLAY_DIR` 下早期四段在首次撤回时截断的原始记录。[回位复核](inference/check_policy_return.py) 还需要 `GRU_PINK_DIR` 和 `MEM_DATA`。这两项检查的输入与本页的七段会话不同。

</details>

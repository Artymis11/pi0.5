# GRU 视觉记忆 · 训练和离线回放

把同一段绿色、灰色到达画面放在两段不同历史后面。第一步如果是粉色，第三次回位后应选黄色。第一步如果是黄色，应选粉色。模型只看每次伸手到达时的顶摄画面。每步的五个输出分别代表粉、灰、黄、绿仍可选，以及 STOP。

## 数据与训练

依赖 Python 3.11、PyTorch、NumPy、Pillow、PyAV 和 PyArrow。默认读取 [Memory 数据处理目录](../../Transformer-MEM/data/buttons.py) 生成的 `review/review.json`、人工复核后的 `review/events.json` 和 `build/lerobot_buttons_20261213_phase_verified`。可用环境变量 `BUTTON_DATA` 改到本机数据根目录，复核清单中的原始视频位置也须有效。原始数据和权重单独保管。

- 四色各采 30 条，核对正式录制阶段，排除黄色第 2 条异常数据。先按颜色各留 6 条，再合成顺序。训练 95 条，留出 24 条。
- 以 J2 反馈峰值指示接近目标的时刻，取前后各 6 帧及峰值帧，裁剪并缩至 32 × 20。三张 RGB 图取平均，减去训练均值，得到 1,920 维输入。
- 全连接层压到 16 维，再用 64 维 GRU 更新历史。每批 24 种顺序各抽 4 组，使用 AdamW 和二元交叉熵训练 500 步，学习率 0.003。该分支只学习剩余颜色集合和停止信号，机械臂动作由另一模型生成。

## 本地运行

在本目录按顺序执行。训练和回放写到 `gru-output`，可用 `BUTTON_RUN` 指定新目录。导出器拒绝覆盖已有 NPZ。

```bash
python visual_memory.py
python demo3_replay.py
python export_gru.py
```

[导出器](export_gru.py) 按早期推理接口重建。它将可信的 `demo3_gru.pt` 转为 12 个数组，包括 `colors`、`mean` 和 10 个网络参数。将输出的 `gru.npz` 在本机放到 [button_sequence.py](../inference/button_sequence.py) 旁边，不要提交这两个权重文件。也可显式指定输入和输出文件名。

## 结果怎样读

[历史对照](memory_result.json) 中，完整历史选对最后一色 144/144，只看第三次到达时为 48/144。[配对回放](paired_replay.json) 用 6 组留出片段交换首色，其余两步固定，末色与第四次后停止均为 12/12。144 种测试组合复用了 24 条示教。布局固定，模型可能利用位置。到达指标来自关节轨迹，缺少按键触发信号，不能据此推断真实按键成功率。

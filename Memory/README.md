# Memory · 四色按键的两种记忆方法

[← π0.5 主页](../)　·　[Transformer MEM](Transformer-MEM/)　·　[GRU 切换 Prompt](GRU-Prompt/)

机械臂每次回到起点，桌上的四个按钮看起来都一样。**下一次该去哪里？** 两版都用同一个 8,810 步单键动作模型，区别在于谁记住历史、谁选颜色，以及怎样告诉动作模型。

| | [Transformer MEM · 时间编码](Transformer-MEM/) | [GRU · 切换 Prompt](GRU-Prompt/) |
|---|---|---|
| 记住什么 | 六个时刻的双摄和七轴状态，加上上一份文字摘要 | 每次到达附近的三张顶摄图，更新 64 维隐藏状态 |
| 怎么选 | 模型写回四色摘要，按模型给出的颜色概率采样 | GRU 预测剩余集合和 STOP，程序校验后从候选中随机选色 |
| 怎么告诉动作模型 | 总指令固定，按选择结果替换动作端的颜色词向量 | 直接切换句子中的颜色词，开始新一段 RTC 推理 |
| 第一组实机顺序 | 黄 → 绿 → 灰 → 粉 | 灰 → 绿 → 粉 → 黄 |
| 现场记录 | [12 月 18 日 · 三机位回放](../实机回放/memory.mp4) · [逐轮决策](Transformer-MEM/evidence/real_session.json) | [12 月 15 日 · 七段指令](GRU-Prompt/evidence/) · [逐段数据](GRU-Prompt/evidence/gru_session.json) |
| 源码 | [时间编码与注意力](Transformer-MEM/model/openpi_mem/siglip.py) · [记忆训练](Transformer-MEM/train/) · [冻结策略](Transformer-MEM/inference/frozen.py) | [GRU 训练](GRU-Prompt/train/) · [剩余颜色与抽取](GRU-Prompt/inference/button_sequence.py) · [指令切换](GRU-Prompt/inference/learned_return/inference_trials.py) |

## 同样回到起点，换掉第一步会怎样？

GRU 的一组留出回放只改最早的颜色。后面两次都用相同的绿、灰片段，第三次回位后，剩下的目标随第一步改变。

| 第一次 | 第二次 | 第三次 | 剩余目标 |
| :---: | :---: | :---: | :---: |
| 粉 | 绿 | 灰 | **黄** |
| 黄 | 绿 | 灰 | **粉** |

[六组配对回放](GRU-Prompt/train/paired_replay.json)检验 GRU 能否记住第一步。[Transformer 的历史消融](Transformer-MEM/evidence/repair_ablation.json)检查的是四色摘要能否写对。两项测试的预测目标不同，分数不能直接比较。

## 共享的部分

两版都使用[同一份单键示教划分](Transformer-MEM/evidence/split.json)与[独立训练的动作模型](Transformer-MEM/train/action_8810/)。95 条训练、24 条留出、1 条排除。两次实机记录都能核对接近和回位，未单独采集开关电信号。

[![12 月 18 日 Transformer MEM 实机回放](../实机回放/memory.jpg)](../实机回放/memory.mp4)

上图和 57 秒回放只对应 **12 月 18 日 Transformer MEM**。12 月 15 日 GRU 的指令、回位和终止情况见[原会话摘要](GRU-Prompt/evidence/)。

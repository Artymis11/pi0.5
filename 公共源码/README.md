# 公共源码 · 从示教到控制

[实验主页](../)　/　[Memory](../Memory/)　/　[多物体泛化](../多物体泛化/)　/　[蓝色纸巾](../蓝色纸巾/)

两个入口分别留给训练和部署。下列文件来自 B601-RS 工程，包含历史分支和可选模式。要确认实拍实际开了什么，先查各项目的运行记录，再看共用代码。

| 顺序 | 入口 | 阅读重点 |
| --- | --- | --- |
| 01　数据 | [检查](scripts/audit_b601_dataset.py) · [转换](scripts/convert_sensecraft_v3_openpi.py) · [拼接](scripts/merge_openpi_recordings.py) | 按录制阶段限定有效帧。正式录制中的抓取、放置和回位都保留，进入休息后的动作不参与训练。 |
| 02　配置 | [B601-RS 注册入口](autodl/b601rs_openpi.py) · [上游版本](autodl/bootstrap_openpi.sh) | 查看两路图像、状态、任务和动作如何映射到 OpenPI。纸巾版本以[专项入口](../蓝色纸巾/源码/b601rs_openpi.py)为准。 |
| 03　训练 | [RTC 实现](autodl/openpi_train_rtc.py) · [Gemma 适配](autodl/openpi_train_rtc_gemma.patch) · [精确保存](autodl/openpi_train_save_exact.patch) | 每个样本从 0–24 步抽取不同长度的干净前缀，给后缀加噪，前缀位置不计入速度预测损失。 |
| 04　选型 | [留快照](autodl/openpi_checkpoint_snapshots.py) · [模型核验](autodl/verify_trained_openpi.py) · [留出比较](autodl/compare_training_rtc_checkpoints.py) | 对齐更新步、数据划分、归一化与动作单位。比较同一留出集，分开看六轴和夹爪。 |
| 05　通信 | [推理服务](autodl/serve_openpi_trained_rtc_live.py) · [图像封装](scripts/openpi_png_proxy.py) · [SSH 传输](scripts/openpi_ssh_png_transport.py) | 观察图像、动作前缀与快照身份的校验。示例未附连接凭据。 |
| 06　执行 | [本机入口](scripts/run_pi05_native_sensecraft.py) · [桥接](scripts/openpi_act_bridge.py) · [RTC 队列](scripts/openpi_live_rtc_queue.py) · [夹爪](scripts/j7_directional_rate.py) | 模型按 30 Hz 时间轴给出动作，队列对齐旧前缀与新后缀，执行侧按 60 Hz 下发。 |
| 07　回看 | [实机日志汇总](scripts/summarize_pi05_live_trial.py) · [重画曲线](plot_records.py) | 区分模型预测、已下发目标与关节实测。重画脚本只读三个模块的脱敏数据。 |

## 从 50 步看一次续接

[纸巾实拍的动作样例](../蓝色纸巾/实机样例/动作块.json)配有真实的[顶摄](../蓝色纸巾/实机样例/front.png)和[腕摄](../蓝色纸巾/实机样例/gripper.png)输入。对照下表读取模型和电机的两个空间。

| 量 | 含义 |
| --- | --- |
| `50 × 32` | 在模型归一化空间内保存续接信息。不要把 32 个通道直接当成 32 个关节。 |
| `50 × 7` | 转到真实动作表示后，每步对应六个臂轴加一个夹爪。 |
| 11 + 39 | 本次前 11 步已经承诺，策略据此前缀生成 39 步新后缀。其他时刻长度会变。 |

### 离线检查

先用顶层 README 的核验命令检查三个任务。下面的队列单测仅需 NumPy。要重画所有图表，在仓库根目录执行第二条命令。

```bash
python -B -m unittest discover -s 公共源码/scripts -p "test_openpi_live_rtc_queue.py"
python -B 公共源码/plot_records.py
```

完整的本机桥接回归还需要 SenseCraft 的 `backend`、本机历史录制元数据、归一化文件、WebSockets 和 msgpack。服务端训练环境另需 JAX、Flax 和固定版 OpenPI。未附商业 SDK、OpenPI 模型文件或机器专用配置。

### 工程布局与差异

- 本目录的 `scripts` 和 `autodl` 对应原 π0.5 工程同名目录。[ACT 兼容层](ACT/autodl/)只收录 π0.5 调用的动作、回位、录像等依赖。原始部署脚本按相邻的 ACT 和 pi0.5 工程找文件，在新机器上需要重新配置本地工程位置、设备和会话环境。
- [文件索引](source-index.json)记录发布副本的 SHA-256 与调整标记。`proj_REPLACE_LOCAL` 和 `rec_REPLACE_LOCAL` 由部署者换成本地项目及录制标识。已替换项目标识、设备序列号、个人路径和旧主机地址。旧 SSH 配置文件在示例中改名为 `remote_transport.json`，旧版 schema 用 `openpi-ssh-png-remote-v1` 代替，v2 名称保持原样。保留的 Linux 标准工作目录和回环地址是部署约定，不能直接用于访问历史实例。
- 断线恢复测试把两个计时窗口显式隔开 100 毫秒，避免 Windows 粗粒度时钟给两个模拟窗口相同截止时间。实机控制逻辑未为此改写。该测试没有覆盖两个窗口同一计时刻度的情况。
- 本次归档只做离线核查。更换机型或环境后需要重新确认坐标方向、起点、夹爪、标定、归一化与双摄绑定。原工程的现场启动和回位验收逻辑保留。

[上游 OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) · [上游许可](../Memory/Transformer-MEM/model/LICENSE)


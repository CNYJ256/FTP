# 06-B · WBC 闭环导航

在 200 Hz CPU PhysX 中使用原有自由基座 G1、地面、关节驱动配置及冻结的 NVIDIA Decoupled WBC。策略和导航均为 50 Hz。双臂分别保持零角自然姿态和实验五包握保持帧，两组均无试件。沿用 2 s 起步准备和 3 s 停稳观测。初态扰动为世界初始航向与左右肩共同俯仰偏移分别取 ±2° 的四个组合。路径目标从起步时的基座实测点出发，方向锁定在 USD 世界坐标，+X 前、+Y 左、+Z 上，转向目标航向为世界坐标 ±90°。[试验条件](plan.md) · [后续验收要求](plan01.md)

导航用基座世界位置、航向和速度反馈，在 0.15 s 预测后计算误差。沿程、横向和航向比例增益分别为 0.95、1.6 和 2.4 s⁻¹。平移时叠加 +0.025 rad/s，补偿原开环实验中长期向右偏航。纯转向的平移指令为零。平移速度上限为前后 0.20 m/s、横移 0.10 m/s，偏航速度上限为 0.30 rad/s。线速度和偏航速度的指令变化率分别限制为 0.45 m/s² 和 0.75 rad/s²。预测平面误差进入 41 mm 且预测航向误差进入 3° 并连续保持 60 ms 后，锁存减速至零。原地转向仅用航向触发此条件。[控制器](../../scripts/attempt_06/navigation.py)

WBC 使用既有命令范数 0.05 在 Balance 与 Walk 间切换。导航参与切换防抖的保持时间上限是 0.10 s。当合成命令趋向越过边界时，控制器可先继续调节仍支持 Walk 的单个分量，并保持两个加速度上限。第一版无限保持的缺陷在自然臂姿短前进 +2° 航向／−2° 肩偏移回合重现。2.06 s 后旧命令反复保持约 `[0.027, −0.001, −0.045]`，横偏在 9.970 s 达 150.334 mm，超过 150 mm，随后超时停稳。修改后只重跑了指令变化的四个回合。以归档物理反馈离线逐样本重算的 80 个回合中，76 个与新版生成的 50 Hz 指令逐值相同，保留原 PhysX 结果。对照表保存了原始元数据、物理反馈、策略记录的 SHA-256 和首次差异。[原失败回合](../../data/attempt_06/navigation/short_grid/wbc_natural_forward/heading_+2_shoulder_-2/verification.json) · [等同性记录](../../data/attempt_06/navigation/revision_2_full_replay.json) · [四个修复回合](../../data/attempt_06/navigation/revision_2_runs)

## 标称结果

平移列为终点平面误差／最大横偏，单位 mm，阈值为 100／150 mm。转向列为世界航向误差和最大平移漂移，阈值为 10° 和 150 mm。停稳先检查 2 s 内恢复双足支撑，再在第 2–3 s 检查双足分别 ≥10 N 的联合支持占比 ≥95% 和基座速度 ≤0.05 m/s。

| 测项 | 自然臂姿 | 持件臂姿 |
| --- | ---: | ---: |
| 前进 0.3 m | 40.24／23.95 mm | 51.61／19.47 mm |
| 前进 5 m | 41.36／79.60 mm | 46.75／51.62 mm |
| 后退 2 m | 43.56／62.38 mm | 35.93／39.38 mm |
| 左移 1 m | 61.69／22.56 mm | 63.96／23.66 mm |
| 右移 1 m | 45.74／26.14 mm | 68.36／22.18 mm |
| 左转 90° | 2.37°／86.69 mm | 3.75°／24.25 mm |
| 右转 90° | 1.83°／72.97 mm | 2.04°／68.06 mm |
| 站立 30 s | 双足率 100% | 双足率 100% |

持件臂姿 5 m 开环回合前进 3.901 m，最大横偏 1.072 m。配对闭环回合最大横偏降至 51.62 mm，停稳窗口基座速度峰值 0.02293 m/s，停稳双足率 100%。全回合 7,404 个反馈样本的几何复查通过，最小净距为 8.669 mm，出现在 16.490 s 的躯干与左肩偏航体之间。[开环原始判定](../../data/attempt_06/runs/wbc_suite_200hz/wbc_carry_forward/verification.json) · [闭环原始判定](../../data/attempt_06/navigation/tuning_suite/wbc_carry_forward/verification.json) · [几何复查](../../data/attempt_06/navigation/tuning_suite/wbc_carry_forward/verification_geometry.json)

## 扰动结果

表中列出四个扰动回合的最大误差，单位和阈值沿用标称表。位置与横偏、偏航与漂移的最大值可能来自不同扰动初态。

| 测项 | 自然臂姿最大误差 | 持件臂姿最大误差 |
| --- | ---: | ---: |
| 前进 0.3 m | 50.26／28.17 mm | 55.06／24.13 mm |
| 前进 5 m | 49.71／85.31 mm | 52.40／56.57 mm |
| 后退 2 m | 44.58／64.45 mm | 39.16／39.24 mm |
| 左移 1 m | 65.48／26.37 mm | 66.67／27.06 mm |
| 右移 1 m | 53.93／29.08 mm | 70.25／26.81 mm |
| 左转 90° | 3.37°／108.94 mm | 5.10°／35.11 mm |
| 右转 90° | 4.88°／89.05 mm | 3.78°／74.72 mm |

旧版验收还对 30 s 站立的 2–30 s 全窗口施加 0.05 m/s 速度上限。自然臂姿标称在 2.035 s 首次越限，测得 0.050061 m/s。肩偏移 −2° 的两个航向扰动也在 2.075 s 首次越限，测得 0.050292 和 0.050297 m/s。三个回合的双足率均为 100%，无跌倒或意外触地，按后续计划站立表仍通过。`verification.json` 同时保留两种口径。[标称回合](../../data/attempt_06/navigation/tuning_suite/wbc_natural_stand/verification.json) · [−2° 航向](../../data/attempt_06/navigation/suite_grid/wbc_natural_stand/heading_-2_shoulder_-2/verification.json) · [+2° 航向](../../data/attempt_06/navigation/suite_grid/wbc_natural_stand/heading_+2_shoulder_-2/verification.json)

## 复跑和回读

以下命令从仓库根目录运行，使用新的输出目录。标称套件的短前行另以 `--task forward --distance-m 0.3` 运行。扰动套件追加 `--disturbance-grid --physx-workers 1`，当时降低单机同时进行多项实验的 CPU 负载。自然臂姿标称 0.3 m 的单 worker 对照生成了与默认线程逐字节相同的物理和策略 NPZ。[单 worker 对照](../../data/attempt_06/navigation/thread_check_natural)

```powershell
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$trial = 'data/attempt_06/navigation/reproduction'
conda run --no-capture-output -n torch python scripts/attempt_06/run.py --closed-loop --policy wbc --arm both --task forward backward left right turn_left turn_right stand --output-dir $trial
$oldPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = Join-Path $env:TEMP 'isaac-attempt03-openusd'
conda run --no-capture-output -n torch python scripts/attempt_06/navigation_verify.py $trial --geometry
$env:PYTHONPATH = $oldPythonPath
```

几何回读使用独立 OpenUSD 及 FCL，按每个持件臂姿回合的全部物理反馈姿态检查躯干和头部与两臂、双手之间的 56 对碰撞体。验收的 `verification.json` 保存跌倒、意外触地、腕点峰值误差、停稳、轨迹、稳速误差、支撑足漂移、指令限幅与模式切换数据。原始记录使用 PhysX 实际下发的目标、具名关节反馈、脚底法向力及带时间戳的策略输入与输出。每个回合都分别归档 `trace.npz`、`policy_trace.npz` 和 `run.json`。[物理入口](../../scripts/attempt_06/run.py) · [验收入口](../../scripts/attempt_06/navigation_verify.py) · [复算入口](../../scripts/attempt_06/navigation_replay.py) · [离线 OpenUSD 安装](../attempt_03/report.md#查看和复跑)

使用下列命令从四个旧批次重算新版指令，输出到临时目录。四个重跑回合共享自然臂姿、+2° 航向和 −2° 肩俯仰设置，首次指令差异均发生在 2.16 s。

```powershell
$nav = 'data/attempt_06/navigation'
conda run --no-capture-output -n torch python scripts/attempt_06/navigation_replay.py "$nav/tuning_short" "$nav/tuning_suite" "$nav/short_grid" "$nav/suite_grid" --output (Join-Path $env:TEMP 'isaac06-navigation-replay.json')
```

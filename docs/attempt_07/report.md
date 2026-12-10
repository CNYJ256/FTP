# 实验七 · 单机带载适应

本轮沿用实验六的 Unitree G1、动态双提手试件与冻结 NVIDIA Decoupled WBC，比较零残差和释放阶段的有界腕指残差。控制频率为 PhysX CPU 200 Hz、WBC 50 Hz、腕指 100 Hz。任务从接近提手开始，目标是起抬、搬运 1 m、停稳并释放试件。坐标为 USD 世界 +X 前进、+Y 向左、+Z 向上，轨迹位置用 m，时间用 s，关节角用 rad，四元数按 xyzw 保存。[实验计划](plan.md) · [实验六末轮](../attempt_06/followup.md)

**结论。** 19 个开发回合和 40 个预留回合均已归档并独立回读。冻结零残差与 44 mm 残差方案各通过 **0/20**，低于 **16/20** 晋级线。预留组合的初始姿态全部超出库存肩部重叠限，3 组执行到释放但补偿均为零。标称冲量改善未转化为安全验收通过。本轮实施离散回合搜索，腿腰控制保持冻结。[配对汇总](../../data/attempt_07/paired_summary.json) · [配对完整性审计](../../data/attempt_07/heldout_integrity.json)

## 基线复跑

独立复跑一次实验六的 0.5 kg 标称末轮，再从实验七入口运行同一零残差条件。两次复跑的 `trace.npz`、`policy_trace.npz` 和 `contacts.npz` 均与实验六末轮逐字节相同。独立几何复查使用实际反馈，覆盖 4,905 个 5 ms 样本与 56 对躯干、头部至臂手碰撞体，按 0.1 mm 容差及库存肩部基准通过。[实验六入口复跑比对](../../data/attempt_07/regression/baseline_regression.json) · [实验七入口比对](../../data/attempt_07/regression/runner_zero_regression.json) · [实体几何复查](../../data/attempt_07/regression/geometry_summary.json)

基线走段有 18 次左右支撑切换，箱底最小净高 42.53 mm，沿杆滑移峰值 4.47 mm，停稳末秒双足支撑率 100%，试件终点误差 35.02 mm。19.815 s 在开指阶段首次报告意外接触，左食指末节对左竖带的首条冲量为 0.01971 N·s。整个释放阶段有 7 个意外法向接触点，冲量峰值 0.09459 N·s、总和 0.21314 N·s。释放后平移峰值 1.02 mm。该回合完成状态机全程，F 安全和任务均未通过。[独立验收与接触数值](../../data/attempt_07/regression/baseline_acceptance.json)

## 残差设计

首次触碰时，双腕相对开指起点沿箱体局部 +X 已前移约 52–54 mm，两个食指关节的开指目标变化均小于 0.001 rad。候选包括修改食指比例、增加前馈退腕，以及用箱位姿与腕目标计算额外退腕补偿。补偿取双侧 44 或 48 mm 的前移参考阈值，单侧最大 12 mm、变化率不超过 0.15 m/s。腕关节仍按原 IK 逐周期限速。记录下发值、物理反馈、释放距离和实际冲量。[残差搜索实现](../../scripts/attempt_07/residual.py) · [运行入口](../../scripts/attempt_07/run.py)

44 mm 候选的额外退腕在 19.790 s 启动。19.825 s 左右食指末节分别接触同侧竖带，法向冲量为 0.02753 和 0.00710 N·s。当时额外退腕为 5.67／6.00 mm，实际前移仍达 51.91／52.31 mm。该段名义参考前推约 0.32 m/s，超过补偿速率上限。整段意外接触冲量峰从 0.09459 降到 0.03322 N·s，接触采样数从 5 增到 18，仍触发 F 安全失效。[44 mm 候选原始回合](../../data/attempt_07/development/cutoff_44mm/nominal)

## 标称筛选

七组均完成全程，均因开指阶段的 PhysX 意外接触未过 F。六组非零残差在首次开指前的 3,905 个物理样本、976 个策略周期与 219,368 条原始接触记录均与零残差逐元素相同。经预设回报比较，44 mm 前移参考阈值方案是标称得分最高的挑战者。[筛选回报](../../data/attempt_07/screen.json) · [开指前独立比对](../../data/attempt_07/regression/release_prefix.json)

| 动作 | 首触时间 s | 意外接触采样数 | 冲量峰值 N·s | 冲量总和 N·s | 终点误差 mm | 回报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 零残差 | 19.815 | 5 | 0.09459 | 0.21314 | 35.02 | −9.4413 |
| 前移参考阈值 44 mm | 19.825 | 18 | 0.03322 | 0.18599 | 35.36 | −8.7719 |
| 前移参考阈值 48 mm | 19.815 | 2 | 0.09170 | 0.15103 | 34.26 | −9.1250 |
| 左侧减少开指并增加退腕 | 19.810 | 4 | 0.08365 | 0.18948 | 34.55 | −9.3818 |
| 双侧增加退腕 | 19.815 | 10 | 0.94866 | 2.59068 | 34.71 | −9.6153 |
| 双侧减少开指并增加退腕 | 19.810 | 10 | 0.09334 | 0.16873 | 35.05 | −9.4399 |
| 双侧减少开指 | 19.815 | 3 | 0.07970 | 0.19280 | 34.95 | −9.2112 |

## 单因素开发复验

44 mm 方案和零残差按七个开发条件逐一配对。两组均为 0/7 通过 F。只有标称和摩擦倍率 0.9 的条件进入释放。倍率 0.9 时，零残差和 44 mm 方案的回报分别为 −8.5892 和 −8.9508。七条件均值分别为 −24.0044 和 −23.9604。44 mm 方案在进入预留评估前冻结。[开发选模与预留组合](../../data/attempt_07/selection.json) · [开发物理记录](../../data/attempt_07/development)

## 释放前失效

0.4 kg 零残差回合在零速 `balance` 阶段于 10.315 s 首次超过 0.075 m/s 基座平速门槛，当时两足仍承重。10.705 s 左足卸载，基座平速已升到 0.281 m/s。10.840 s 右踝滚转链接首次碰到箱底，法向冲量 0.04701 N·s。直到 11.010 s 才出现沿杆滑移超过 5 mm。回合在 16.770 s 等待平衡超时。实测定序将这组失败定位到开指之前的带载平衡，释放残差的触发条件尚未到达。[0.4 kg 原始回合](../../data/attempt_07/development/zero/mass_0p4)

0.6 kg 零残差回合进入 `stop` 后，双足支撑、双手承托和箱底净高始终达到状态机门槛。基座平速反复超过 0.075 m/s，连续达标的最长区间首末样本相隔 470 ms，低于 650 ms 的停稳要求，于 21.690 s 超时。[0.6 kg 原始回合](../../data/attempt_07/development/zero/mass_0p6)

## 预留配对结果

| 冻结方案 | F 通过 | 进入释放 | 平衡超时 | 接管超时 | 停稳超时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 零残差 | 0/20 | 3 | 10 | 4 | 3 |
| 44 mm 前移参考阈值 | 0/20 | 3 | 10 | 4 | 3 |

20 组均为双方失败，获得和失去的通过条件各为 0，双侧精确 McNemar 检验 p = 1。40 个预留回合均在 `approach` 的 0.005–0.035 s 首次超出库存肩部允许重叠，超出量为 0.033–0.932 mm。19 个开发回合的逐样本实体几何均通过。预留矩阵的航向与肩部扰动组合因此限制了对合格初态下释放性能的外推。[预留几何](../../data/attempt_07/heldout_geometry.json) · [开发几何](../../data/attempt_07/development_geometry.json)

17 组在开指前结束，两版原有逐步物理数据、下发目标、策略和接触记录全程逐元素一致。其余三组为 `heldout_13`、`heldout_15` 和 `heldout_17`，两版均完成状态机流程，释放阶段均无意外 PhysX 冲量，终点误差分别为 62.70、5.96 和 15.30 mm。三个候选回合中的额外退腕全程为 0，下发关节目标与对照一致。这次预留评估给出了完整任务的失败率，主动退腕在满足初始几何门槛的扰动条件下的收益仍缺少观测。[实际输入、原始档案及配对前缀审计](../../data/attempt_07/heldout_integrity.json)

## 复跑与独立验收

从仓库根目录使用 Conda `torch` 和 Isaac Sim 6.2.0.0。先执行 `develop`，再用它写出的 `selection.json` 启动预留对照。每个回合保留请求目标、PhysX 实际下发的驱动目标、实测关节与箱体姿态、50 Hz 策略轨迹，以及逐物理步的接触点和冲量。`run.json` 保存条件、策略和源码哈希、试件质量、PhysX 质心与惯量读回和摩擦设置。开发回报按接触、漂移、终点误差、滑移和完成状态计算，F 安全和任务按单独的物理门槛验收。

```powershell
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$trialRoot = 'data/attempt_07/retest'
conda run --no-capture-output -n torch python scripts/attempt_07/run.py $trialRoot develop
conda run --no-capture-output -n torch python scripts/attempt_07/run.py $trialRoot heldout
$env:PYTHONPATH = Join-Path $env:TEMP 'isaac-attempt03-openusd'
conda run --no-capture-output -n torch python scripts/attempt_07/check_geometry.py audit "$trialRoot/development" "$trialRoot/heldout" --output "$trialRoot/geometry.json"
conda run -n torch python scripts/attempt_07/run.py $trialRoot summarize
```

独立几何环境沿用实验三的 OpenUSD 和 FCL。几何检查针对实际姿态下躯干、头部与臂手之间的 56 对碰撞体。试件意外接触的判定来自 PhysX 实测冲量。回放独立验收时，`evaluation.json` 只将有对应轨迹哈希且带实体几何报告的回合计作完整配对。[OpenUSD 与 FCL 安装说明](../attempt_03/report.md) · [评估与配对汇总](../../scripts/attempt_07/evaluate.py)

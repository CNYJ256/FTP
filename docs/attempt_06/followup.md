# 实验六后续 · 0.5 kg 单机闭环搬运

本轮按[后续研究计划](plan01.md)检验 NVIDIA Decoupled WBC 能否接管单台 Unitree G1 的腰腿，并与实验五的真实接触包握组合，在平地自主搬运 0.5 kg 试件。沿用[原实验的场景、资产和冻结权重](report.md)。PhysX 中箱体是动态刚体，双手通过原碰撞体和摩擦承托。仿真采用 USD 世界轴，+X 前进、+Y 向左、+Z 向上。轨迹位置以米、时间以秒、角度以弧度保存，四元数顺序为 xyzw。

## 收尾结论

单台 G1 已用冻结 WBC 完成 0.5 kg 带载接管、交替迈步和完整抬放流程。06-F 综合验收未通过。终点误差达标的回合在释放时报告了手指与竖带的物理接触。通过安全与实体几何检查的 1.65 s 停稳候选终点误差为 158.63 mm，超过 100 mm 上限。完整的四组扰动搬运未执行。[1.65 s 停稳判定](../../data/attempt_06/loaded_transport/stop_sweep_r18/stop_1.65s/acceptance_loaded.json) · [最后一轮标称判定](../../data/attempt_06/loaded_transport/clearance_r29/nominal/acceptance_loaded.json)

| 阶段 | 已验证的结果与遗留项 |
| --- | --- |
| 06-A 分级验收 | 复查 56 个 PhysX 和 4 个 MuJoCo 归档回合，原判定和原始数据保留。 |
| 06-B 位置导航 | 16 个标称和 64 个扰动条件通过本计划口径，40 个持件臂姿回合通过几何复查。试验均无真实负载。 |
| 06-C 仿真时钟 | 完成 15 个物理回合，B、C 均通过三项对照，后续采用 B。 |
| 06-D 动态上肢 | 标称原地抬放通过安全与基础任务，精度级未通过。腰部扰动回合在下降时滑移越限。 |
| 06-E 冻结 WBC 接管 | 实测无载接管、带载 3 s 与 10 s Balance、左右支撑切换和交替迈步。10 s Balance 期间高度和姿态仍有偏差，0.3 m 候选停步后超时。 |
| 06-F 1 m 搬运 | 标称回合尚未同时满足零意外接触与终点误差上限。四组扰动仅完成抓握筛选，尚无完整搬运判定。 |

## 分级验收和时钟

独立回读将安全、基础任务和精密控制分级。旧结论与原始记录均保留。56 个旧 PhysX 回合和 4 个上游 MuJoCo 参考回合已复查。50 个 PhysX 无载回合中 49 个通过安全、30 个通过任务和精度。6 个 PhysX 带载回合中 3 个通过安全和任务，2 个通过精度。600 Hz 原地基线通过安全和基础任务，精密控制未通过。箱底连续位于 45–55 mm 的最长区间约 1.24 s，保持段箱体俯仰峰值为 4.764°。[分级验收入口](../../scripts/attempt_06/acceptance.py) · [600 Hz 分类结果](../../data/attempt_06/runs/baseline_static_600hz/acceptance.json) · [上游参考回合](../../data/attempt_06/upstream)

五组时钟共完成 15 个配对回合。组合 B（200 Hz 物理、50 Hz 冻结步态策略、100 Hz 腕指）与组合 C（200／50／200 Hz）均通过无载站立、0.3 m 起停与原地抬放。后续优先采用计算量较低的 B。B 的 30 s 站立双足支撑率为 100%，0.3 m 终点误差为 92.41 mm。B 的 0.5 kg 抬放在精密高度窗口内连续保持 2.875 s，释放后水平位移约 0.011 mm。时钟对照复用相同参考，按物理时间插值并保留逐步数据。[五组结果与诊断](clock_sweep.md) · [原始数据](../../data/attempt_06/clock_sweep) · [02 时钟对照视频](../../render/attempt_06/followup/02_physical_clock.mp4)

## 闭环导航

导航将世界位置与航向误差转成机体速度，加入横向纠偏、速度与加速度限制、目标捕获和停止判定。200 Hz 下两种臂姿的 0.3 m 前行均通过。自然／持件臂姿的终点误差分别为 40.24／51.61 mm，横偏峰值分别为 23.95／19.47 mm，停稳双足支撑率均为 100%。[短程回合](../../data/attempt_06/navigation/tuning_short)

持件臂姿前进 5 m 的开环回合横偏峰值为 1.072 m，闭环回合降为 51.62 mm。闭环终点平面误差为 46.75 mm，最终航向误差为 1.55°，停稳窗双足支撑率为 100%。闭环回合使用 7,404 个 PhysX 样本，逐样本检查实体几何。[开环判定](../../data/attempt_06/runs/wbc_suite_200hz/wbc_carry_forward/verification.json) · [闭环判定](../../data/attempt_06/navigation/tuning_suite/wbc_carry_forward/verification.json) · [几何检查](../../data/attempt_06/navigation/tuning_suite/wbc_carry_forward/verification_geometry.json) · [01 开闭环对照视频](../../render/attempt_06/followup/navigation_feedback.mp4)

两种臂姿的 16 个标称回合与 64 个扰动条件均已有判定。修正防抖后，76 个试验在同一历史反馈下生成逐周期完全相同的命令，只重跑了 4 个指令实际发生变化的回合。站立以 `plan01` 的 30 s 无跌倒和双足支撑率为主判据，自然臂姿的旧版峰速超限仍列在报告里。[完整导航报告](navigation.md) · [分级验收说明](acceptance.md)

## 双腕、接管和任务状态机

抓取接近和包握复用实验五的原参考。上层控制读取实时躯干、箱体、双腕、双足和承托力。起抬及释放由接触和离地状态触发。双腕按实际躯干坐标解算，腕指控制使用力和沿杆滑移反馈，落地后用试验五验证过的张手与腕部下移配合脱离。接管前以实测状态预填充 WBC 的历史观测。接管阶段在关节限位内渐变腿腰目标和 PD 增益，力矩上限沿用库存配置。

首版实测中，固定腕部对照因张手后仍贴杆而在 15.110 s 超时。首版绝对坐标双腕目标也导致持件振荡，试件和双足承托间歇中断。高度闭环回合的保持阶段箱底范围为 24.66–89.10 mm。把双腕反馈限定在名义抓姿附近并按时间常数平滑后，高度闭环、姿态补偿和承托反馈回合都完成了原地抬放。回撤止于已经脱离提手的姿态，从而通过逐样本肩部几何复查。动态标称回合通过安全与基础任务，保持段俯仰峰值为 2.073°，超过精度级的 2°。给腰施加 ±1° 小幅俯仰时，动态持件持续了 4.005 s，随后的下降阶段沿杆滑移在 9.990 s 越过 5 mm。[首版失败原档](../../data/attempt_06/upper_body/screen_r02) · [回撤复测](../../data/attempt_06/upper_body/withdrawal_r04) · [03 固定腕姿与双腕反馈](../../render/attempt_06/followup/upper_feedback.mp4)

1.6 s 首次渐变接管于 9.665 s（45.3% 控制权）双足同时卸载，随后右手沿杆滑移越限，左右踝俯仰驱动都达到约 50 N·m。缩短到 0.30 s 并将接管后的目标箱底从 50 mm 提高至 60 mm 后，完成了 3 s Balance 和 1 m 搬运流程。第一次完成全流程的 1 m 试验仍未通过验收，19.785 s 左食指末节碰撞左竖带。该回合终点平面误差 32.87 mm、最大横偏 33.00 mm，箱底行走最小净高 42.53 mm，18 次左右换脚，最后一秒双足支撑率 100%。[1.6 s 失败轨迹](../../data/attempt_06/handover/screen_r01/e3_balance_3s) · [0.30 s 首次全程轨迹](../../data/attempt_06/handover/fast_r02/nominal_1m) · [04 直接与渐变接管筛选](../../render/attempt_06/followup/loaded_handover.mp4)

随后按相同腕指控制、60 mm 持件目标和放手轨迹重做直接与 0.30 s 渐变配对。两组的 3 s 带载 Balance、落地与释放均通过安全、基础任务和逐样本几何复查。渐变接管将腿腰目标的单物理步峰值改变量从约 0.52 rad 降到 0.03 rad。Balance 期间的俯仰峰值分别为 8.05° 和 9.19°，作为持件控制的剩余偏差记录。以 0.30 s 渐变延长至 10 s 的试验在 17.980 s 首次出现试件意外接触。[匹配条件配对原档](../../data/attempt_06/handover/paired_r03)

10 s Balance 复验采用 1.6 s 渐变与 50 mm 持件目标。试件连续离地 10.18 s，双足支撑率为 100%，落地释放和几何检查均通过。最小箱底高度为 24.95 mm，连续达到 30 mm 的最长区间为 3.395 s，俯仰峰值为 11.13°。[10 s 原始回合与验收](../../data/attempt_06/handover/balance10_r04)

锁住停稳后实际腿腰姿态并逐渐提高阻抗，有助于保住落箱时的双足支撑。地面开始承托后，仍在施力的手指会拖动试件。慢速下降组接触地面后 0.25 s 内，腕部世界 X 位移达到 11.43–12.99 mm，同钟原地基线对应值为 1.47–1.52 mm。首次落地 10 ms 后左中指末节与左锚件发生接触。触地后下移双腕和减小指部预紧只降低了首个冲击，仍没有获得持续静止。后续把水平腕位锁在停步后的世界位置，下降到地面承担试件重量后再开指。[保持腿腰姿态](../../data/attempt_06/loaded_transport/stance_r06/nominal) · [减速下降](../../data/attempt_06/loaded_transport/lower_r07/nominal) · [触地卸腕](../../data/attempt_06/loaded_transport/unload_r08/nominal) · [05 单步与连续步态对照](../../render/attempt_06/followup/loaded_step_vs_wbc.mp4)

箱底中心沿 X 的突变与试件绕提手俯仰同步。停止后的消摆回合在 19.815 s 进入下降，随后仍出现手杆滑移与双足卸载。单独加快开指并延后回撤可以避免先碰竖带，但首次意外接触改为 20.215 s 躯干碰箱面。另一组试验因此保留成功落地的原控制，在开指开始才接手腿腰阻抗。[消摆原档](../../data/attempt_06/loaded_transport/settle_r10/nominal) · [快速开指原档](../../data/attempt_06/loaded_transport/quick_r11/nominal) · [06 首次全程双视角与失败字幕](../../render/attempt_06/followup/loaded_transport_full.mp4)

初态扰动先跑了四个 9 s 抓握筛选。三组完成抬升并进入接管，−2° 航向／−2° 肩俯仰组在双手接触门槛处超时。此筛选只覆盖抓握和抬升，最终扰动验收需要完整搬运和释放。[四组短回合](../../data/attempt_06/loaded_transport/grasp_disturbance_screen)

复用通过 3 s Balance 验收的释放关节增量后，1 m 回合只剩左食指与竖带接触，终点误差为 31.47 mm，末秒双足率为 100%，释放后位移为 3.04 mm。仅保留部分食指屈曲使同一处冲量从 0.0422 N·s 降至 0.0319 N·s。使用真实腕姿和指角进行离线扫掠时，释放前 0.65 s 的左手最小净距为 −0.15 mm，在试件坐标系后移 5 mm 可使这组记录姿态的最小净距增为 4.86 mm。单侧与双侧各退 5 mm 的物理回合仍报告意外接触。双侧退腕 12 mm 后，首次意外接触改为右食指与右竖带，冲量为 0.00320 N·s，终点误差为 34.28 mm。[释放增量回合](../../data/attempt_06/loaded_transport/reference_r17/nominal) · [食指幅度回合](../../data/attempt_06/loaded_transport/index_r19/nominal) · [双侧退腕 5 mm](../../data/attempt_06/loaded_transport/wrist_r21/nominal) · [双侧退腕 12 mm](../../data/attempt_06/loaded_transport/wrist_r22/nominal)

去掉退腕修正，单独改变停稳保持时间的六组对照中，最短 1.65 s 的回合安全且通过逐样本几何复查。末秒双足率为 100%，释放后位移为 0.56 mm，箱体终点超过目标约 159 mm。步态结束时提手中点在目标前约 37 mm，至开指时试件俯仰为 −5.2°，箱底中心因转动提前落在目标前方约 158 mm。以实测间距作位置补偿的复测仍用物体相对起点的 1 m 目标验收。[停稳时间对照](../../data/attempt_06/loaded_transport/stop_sweep_r18)

最后完成的标称回合采用双侧退腕 5 mm、4 mm 净空门槛和 45% 食指释放幅度。净空检查在 19.600 s 放行，19.815 s 的开指阶段仍发生左食指与左竖带接触，冲量为 0.01971 N·s。回合结束于 24.525 s，共 4,905 个物理样本。逐样本机器人实体几何复查通过，终点误差 35.02 mm，末秒双足支撑率 100%，释放后位移 1.02 mm。按零意外接触判据，该回合未通过安全与基础任务。[最后一轮参数与原始反馈](../../data/attempt_06/loaded_transport/clearance_r29/nominal/run.json) · [几何回读](../../data/attempt_06/loaded_transport/clearance_r29/nominal/verification_geometry.json) · [验收判定](../../data/attempt_06/loaded_transport/clearance_r29/nominal/acceptance_loaded.json)

六段成片均来自物理反馈，回放校验记录归档于成片同目录。06 保留首次贯通的失败回合，字幕标记了接触事件。筛选过程中提前终止的回合按各自的 `run.json` 记录终止阶段，带 `acceptance_loaded.json` 的目录可查独立判定。[五段回放校验](../../render/attempt_06/followup/validation.json) · [时钟回放校验](../../render/attempt_06/followup/clock_validation.json)

## 复跑和数据

在仓库根目录用 Conda `torch` 和原实验的 Isaac Sim 环境复跑。每次指定新输出目录。下例分别覆盖原地双腕反馈与首次完整 1 m 回合的标称条件。几何回读使用实验三安装的独立 OpenUSD 和 FCL。记录目录中的 `run.json` 保留每个实际回合的参数与控制器哈希。[独立 OpenUSD 安装说明](../attempt_03/report.md)

```powershell
conda run --no-capture-output -n torch python scripts/attempt_06/loaded_run.py data/attempt_06/upper_body/retest --matrix upper
conda run --no-capture-output -n torch python scripts/attempt_06/loaded_run.py data/attempt_06/loaded_transport/retest --mode wbc --distance 1 --transfer-s 0.30 --carry-height 0.060 --release-clearance 0
$env:PYTHONPATH = Join-Path $env:TEMP 'isaac-attempt03-openusd'
conda run -n torch python scripts/attempt_06/geometry_feedback.py data/attempt_06/upper_body/retest/dynamic
conda run -n torch python scripts/attempt_06/geometry_feedback.py data/attempt_06/loaded_transport/retest
conda run -n torch python scripts/attempt_06/loaded_verify.py data/attempt_06/upper_body/retest/dynamic --profile D
conda run -n torch python scripts/attempt_06/loaded_verify.py data/attempt_06/loaded_transport/retest --profile F
```

带载回合的 `trace.npz` 同时包含控制器请求目标、PhysX 实际设定目标、实测关节和投影力矩。`policy_trace.npz` 保存独立的 50 Hz 策略指令、历史观测、ONNX 输出和接管权重。`contacts.npz` 保存物理步的碰撞对、点位、冲量和力。`run.json` 保存仿真时钟、物体质量、驱动和状态切换。后续训练可用 `training_io.control_transitions()` 离线读取控制边界前后的真实状态和已经下发的动作。本轮未开展强化学习训练。[训练数据读取入口](../../scripts/attempt_06/training_io.py)

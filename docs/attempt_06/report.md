# 实验六 · G1 预训练步态和 0.5 kg 试件

NVIDIA Decoupled WBC 在 200 Hz PhysX 中是唯一通过 0.3 m 起停验收的冻结步态，持件臂姿的短前行扰动通过 4/4。两种臂姿在标称条件下均完成双向转身和停稳，八个长程平移回合均未达轨迹验收。600 Hz 双时钟准备试验中，WBC 的无载持件站立发生跌倒，原腿控制器的 0.5 kg 原地保持也降至 1.240 s。带载试验止于原地基线门槛，使用预训练步态的接管、带载换脚和 1 m 搬运待验证。

## 场景与控制时钟

在 Windows、Conda `torch` 和 Isaac Sim 6.2.0.0 标准 Kit 中运行。无载比较使用同一个自由基座、43 个关节的 G1 USD，物理自碰关闭，CPU PhysX 采用 TGS，关节位置／速度迭代次数为 32／1。物理步进 200 Hz，策略每 4 步运行一次。地面静／动摩擦 0.8／0.7，恢复系数 0，重力 9.81 m/s²。平地边长取 16 m，供 5 m 直行验收使用。两套控制器共用实验四已验证的下身初始姿态和 0.744 m 骨盆高度，回合独立重置。自然上肢目标取零角，持件上肢取实验五新提手包握的 5.9 s 保持帧。持件腕姿以躯干坐标给定，沿用该帧的双腕逆解。两组无载回合均无试件。[实验六计划](plan.md) · [无载入口](../../scripts/attempt_06/run.py) · [包握参考](../../data/attempt_05/new_wrap_target.json)

策略通过名称收取 12 或 29 路反馈，并给 12 或 15 路腿腰位置目标。USD 角度驱动参数由上游的每弧度 PD 增益转换为每度参数，非策略关节使用库存保持驱动。各控制器沿用相同的库存力矩上限。PhysX 的关节目标按 USD 限位裁剪，策略上次动作递推仍用原始输出。活动命令在 2 s 后开始，以仿真时间做 0.4 s 线性加减速，目标位移决定巡航时长。世界坐标 +X 向前、+Y 向左、+Z 向上，归档四元数为 xyzw，躯干腕点单位为 m，向策略送入机体系角速度。关节映射、角度限位、PD 和权重哈希随每个回合保存。[策略清单](../../data/attempt_06/policies/manifest.json)

## 上游 MuJoCo 和映射复核

对固定版本的部署循环注入按仿真时间的命令，使用上游 XML 与 PD，替换 GUI 和键盘输入。站立给零速 30 s。短段先站 1 s，命令前进 0.20 m/s 共 1.5 s，再发零速 3 s，统计最后一秒。上游同一观测状态经具名反馈送入本地适配器，记录首周期输入 RPY／相位等观测项、原始输出和目标角，另核对全回合最大差。宇树最大观测和动作差均为 1.43×10⁻⁶，目标角差为 3.58×10⁻⁷ rad。WBC 的三项最大绝对差均为 0，两者均过 10⁻⁵ 对齐线。[上游运行入口](../../scripts/attempt_06/upstream.py) · [上游原始数据和首周期](../../data/attempt_06/upstream)

| 上游场景 | 30 s 站立 | 0.3 m 指令及末段停止 |
| --- | --- | --- |
| 宇树 MuJoCo | 末秒双足接触率 7.84%，速度峰值 0.184 m/s，未过 | 从起步量起前进 0.331 m，末秒双足率 7.84%、速度峰值 0.183 m/s，未过 |
| NVIDIA WBC MuJoCo | 末秒双足接触率 100%，速度峰值 3.14×10⁻⁶ m/s，通过 | 从起步量起前进 0.265 m，末秒双足率 100%、速度峰值 0.021 m/s，通过 |

上游在 0.793 m、腿关节为零的初态下，以显式 PD 力矩闭环进入各自默认角。宇树 MuJoCo 只驱动腿，机器人总质量 32.107 kg。WBC MuJoCo 模型总质量 34.394 kg，按零角驱动上肢。PhysX 机器人总质量 34.236 kg，腿部从实验四的屈膝初态开始。两引擎都用半径 5 mm 的足底球，左脚后组球中心的前后位置相差 30 mm。质量、碰撞布置、求解器、驱动时序和初态同时存在差异，跨引擎结果用于定位复现范围。候选选择依据同一 PhysX 场景内的对照。[宇树上游配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml) · [WBC 上游配置](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/decoupled_wbc/sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml)

## PhysX 无载筛选

站立从第 2 s 后到第 30 s 统计双足同时各 ≥10 N 的样本占比和速度峰值。行走从命令起点量位移，发零速后第 2–3 s 统计停止，阈值为双足支撑率 ≥95%、速度峰值 ≤0.05 m/s。两套控制器均运行完整的四个回合，均未跌倒。首个越限列取每回合的实际失败观测。八个回合分别从物理及策略原始轨迹重算，核对了策略周期、观测按名提取与实际目标保持。[筛选原始回合及判定](../../data/attempt_06/runs/screen_200hz)

| 控制器与姿态 | 30 s 站立 | 0.3 m 起停 |
| --- | --- | --- |
| 宇树，自然 | 未过。2.005 s 骨盆速度 0.175 m/s，双足率 11.63%。 | 未过。3.720 s 横偏 0.15010 m，最终前进 1.463 m，双足率 13.0%，停步窗峰速 0.498 m/s。 |
| 宇树，持件 | 未过。2.005 s 左足 0 N，双足率 12.80%。 | 未过。4.940 s 横偏 0.15028 m，最终前进 2.058 m，双足率 13.0%，停步窗峰速 0.564 m/s。 |
| WBC，自然 | 未过。2.035 s 峰值判定首次越限至 0.050061 m/s，全窗峰值 0.050299 m/s，末秒峰值 0.021419 m/s，双足率 100%。 | 通过。前进 0.224 m，双足率 100%，停步窗峰速 0.031 m/s。 |
| WBC，持件 | 通过。速度峰值 0.047951 m/s，双足率 100%。 | 通过。前进 0.208 m，横偏 0.021 m，双足率 100%，停步窗峰速 0.027 m/s。 |

WBC 自然组和持件组的稳速段平面速度 RMSE 分别为 0.116 和 0.128 m/s。持件组左／右腕点峰值误差为 1.049／1.186 mm，低于 30 mm，按关节反馈重建的旋转误差峰值为 0.605°／0.720°。两种臂姿均在 2.120 s 切到 Walk，在 3.800 s 切回 Balance，3.900 s 的命令归零。自然及持件姿态在归零后分别向后回稳 14.1 和 6.3 mm，宇树两组分别继续前移 0.862 和 1.212 m。逐步用 PhysX 反馈核对 1,380 样本和 56 对碰撞体。WBC 最小净距为 8.672 mm，宇树为 8.470 mm，均出现在左肩偏航体与躯干之间。WBC 进入长程无载测项。[WBC 持件短段几何](../../data/attempt_06/runs/screen_200hz/wbc_carry_forward/verification_geometry.json) · [宇树持件短段几何](../../data/attempt_06/runs/screen_200hz/unitree_carry_forward/verification_geometry.json)

## WBC 长程与转向

200 Hz 下，自然和持件两组均跑完前进、后退、横移及双向转身。位移从起步前的反馈点量至结束，横偏是相对任务起点直线的峰值。表中距离沿各自指令方向计正，转向按左正右负。每个方向的速度 RMSE、逐支撑区间足部漂移、首个越限的部件、时间和阈值见各回合记录。[全套标称回合](../../data/attempt_06/runs/wbc_suite_200hz)

| 测项 | 自然臂姿 | 持件臂姿 |
| --- | --- | --- |
| 前进 5 m | 4.140 m，横偏峰值 0.997 m，11.510 s 横偏首越限。 | 3.901 m，横偏峰值 1.072 m，10.820 s 横偏首越限。 |
| 后退 2 m | 1.870 m，15.400 s 终点误差 0.1305 m。 | 1.925 m，10.485 s 横偏首越限，横偏峰值 0.248 m。 |
| 左移 1 m | 0.555 m，15.400 s 终点误差 0.445 m。 | 0.631 m，15.400 s 终点误差 0.369 m。 |
| 右移 1 m | 0.759 m，15.400 s 终点误差 0.241 m。 | 0.721 m，11.755 s 横偏首越限，横偏峰值 0.170 m。 |
| 左转 90° | +80.103°，平移峰值 0.083 m，通过。 | +80.169°，平移峰值 0.025 m，通过。 |
| 右转 90° | −92.917°，平移峰值 0.085 m，通过。 | −96.381°，平移峰值 0.066 m，通过。 |

12 个回合的停稳窗双足支撑率均为 100%。四个平移方向在两种臂姿下合计 0/8 通过，双向转身合计 4/4 通过。持件 5 m 测项的稳速段速度 RMSE 为 0.117 m/s，支撑脚踝滚转链接的单次支撑水平漂移峰值为 3.14 mm。该回合的 6,080 个物理样本和两次持件转身各 2,128 个样本均通过碰撞体复查。最小净距分别为 8.672、8.675 和 8.678 mm，部件均为左肩偏航体与躯干。[持件前进几何](../../data/attempt_06/runs/wbc_suite_200hz/wbc_carry_forward/verification_geometry.json) · [左转几何](../../data/attempt_06/runs/wbc_suite_200hz/wbc_carry_turn_left/verification_geometry.json) · [右转几何](../../data/attempt_06/runs/wbc_suite_200hz/wbc_carry_turn_right/verification_geometry.json)

## 200 Hz 初态扰动

对每个标称通过项，将初始航向与左右肩共同的初始俯仰偏移各取 ±2°，做四组配对。任务方向固定在世界坐标，控制器从初态反馈收敛到各自的上肢目标。自然臂姿和持件臂姿的 0.3 m 短段均为标称 1/1、扰动 4/4，持件臂姿 30 s 站立也是 1/1 和 4/4。[站立与短段的扰动回合](../../data/attempt_06/runs/wbc_short_grid_200hz)

| 90° 转向 | 自然臂姿标称／扰动 | 持件臂姿标称／扰动 |
| --- | --- | --- |
| 左转 | 1/1，2/4 | 1/1，1/4 |
| 右转 | 1/1，4/4 | 1/1，4/4 |

两种臂姿的左转均未达 3/4 的晋级线。五条扰动失败都在 10.640 s 终点出现偏航欠转，绝对误差为 10.192°–12.953°，阈值 10°。持件左转仅在航向与肩俯仰均为 +2° 时通过。总计 28 个扰动回合通过 23 个，四向平移的标称回合未过晋级线。16 个持件扰动回合全部通过几何复查，最小净距为 8.465 mm，发生于航向、肩俯仰均为 +2° 的短前行，在 0.045 s 的左肩偏航体与躯干之间。[转向扰动及首个越限](../../data/attempt_06/runs/wbc_suite_grid_200hz) · [最小净距回合](../../data/attempt_06/runs/wbc_short_grid_200hz/carry/wbc_carry_forward/heading_+2_shoulder_+2/verification_geometry.json)

## WBC 持件臂姿的 600 Hz 无载复测

沿用 200 Hz 筛选的初态、持件关节参考和运动命令，物理频率提高至 600 Hz，腿腰策略仍为 50 Hz，每 12 个物理步更新。站立回合在 2.340 s 的骨盆速度 0.050128 m/s 先超过 0.05 m/s，2.822 s 左足卸载至 0 N，右足 298.03 N，整个可用统计窗的双足率为 36.96%。24.818 s 骨盆低至 0.44917 m，低于 0.45 m 跌倒阈值并终止。[600 Hz 站立](../../data/attempt_06/runs/wbc_carry_screen_600hz/wbc_carry_stand/verification.json)

短前行仍停稳。实测 0.145 m，6.900 s 终点误差 0.155 m，超过 0.10 m，200 Hz 配对回合实测为 0.208 m。600 Hz 停稳窗双足率为 100%，速度峰值 0.021 m/s。两回合时钟和目标保持校验通过，站立至终止和短前行的最小躯干／手臂净距分别为 8.582 和 8.647 mm。600 Hz 的带载之前已有步态时钟敏感性和原地持件高度两项独立失败证据。[600 Hz 短段](../../data/attempt_06/runs/wbc_carry_screen_600hz/wbc_carry_forward/verification.json)

## 同时钟带载基线

试件沿用实验五的单个 0.500 kg 动态刚体，杆中心距 344 mm，初始杆高 860 mm。手和试件静／动摩擦 0.6／0.5。三组运行共用相同关键帧及 120 Hz 控制时钟，只改变每控制帧的物理子步数。两项 120 Hz 回合重现实验五的结论，共同轨迹、接触字段逐数组相等。[复跑入口](../../scripts/attempt_06/carry_baseline.py) · [试件与接触配置](../../data/attempt_06/runs/baseline_static_120hz/run.json)

| 物理频率 | 原地抬放 | V7 单步 |
| --- | --- | --- |
| 120 Hz | 通过。1,728 样本，最长合格保持 3.092 s。 | 通过。2,412 样本，右足落点误差 8.06 mm、移动段沿杆滑移峰值 0.91 mm。 |
| 240 Hz | 未过。3,456 样本，最长合格保持 1.829 s，10.550 s 张手时左食指末节碰左竖带。 | 未过。4,824 样本，合格保持 2.650 s，12.683 s 收脚时手部竖向合力降至 −0.133 N。 |
| 600 Hz | 未过。8,640 样本，最长合格保持 1.240 s。 | 未过。12,060 样本，最长合格保持 1.717 s。 |

六回合均从原始 NPZ 重算验收。汇总还记录起抬时试件俯仰和接触力矩、释放时部件对和接触力、每手接触中断、原始档哈希。[基线诊断汇总](../../data/attempt_06/carry_baselines.json)

在 600 Hz 原地试验中，两足支撑、连续手杆接触、杆向滑移和释放均达标。进入保持相的首样本在 5.902 s，箱底仅 42.323 mm，低于 45 mm。保持阶段箱底在 41.642–55.212 mm，连续落在 45–55 mm 的最长区间是 1.240 s，低于 2 s。起抬时手对试件质心绕世界 Y 的接触力矩峰值，从 120 Hz 的 0.297 N·m 增至 600 Hz 的 3.342 N·m，保持段的箱体俯仰峰值从 1.128° 增至 4.764°。[120 Hz 原始回合](../../data/attempt_06/runs/baseline_static_120hz) · [600 Hz 失败回读](../../data/attempt_06/runs/baseline_static_600hz/verification.json)

600 Hz 的 V7 仍能保持箱底离地完成右脚一步，落脚误差约 8.63 mm。起步前的最长合格保持为 1.717 s。12.665 s 收脚时，两手对试件的竖向合力降至 −0.00332 N，低于正向承托要求。15.600 s 落箱时，右中指末节触及右锚件 B。上述结果来自原腿控制器。双时钟带载接管需要先恢复 600 Hz 原地合格保持，本轮在该前置条件处停止带载升级。[V7 600 Hz 回读](../../data/attempt_06/runs/baseline_v7_600hz/verification.json)

## 对照视频

六段视频以分屏同步显示 PhysX 原始反馈。画面逐帧取最接近播放时刻的实测样本，使用 43 路具名关节、基座位姿和试件刚体位姿重建。字幕标出仿真时间、速度倍率、对应的反馈值和验收结果。600 Hz 站立跌倒终止后保留该组末帧，并在画面标明时间范围。前行片地面的短线标出验收起点和目标。

| 视频 | 左右对照 | 时长与倍率 |
| --- | --- | --- |
| [0.30 m 短前行](../../render/attempt_06/short_forward.mp4) | WBC 与宇树，同为 200 Hz 持件臂姿，无试件 | 6.96 s，1× |
| [5 m 前行](../../render/attempt_06/long_forward.mp4) | WBC 自然臂姿与持件臂姿，无试件 | 15.25 s，2× |
| [原地转 90°](../../render/attempt_06/turns.mp4) | WBC 持件臂姿左转与右转，初始航向和肩俯仰均偏移 −2° | 10.71 s，1× |
| [30 s 零速站立](../../render/attempt_06/standing_clock.mp4) | WBC 持件臂姿，200 与 600 Hz 物理频率 | 15.04 s，2× |
| [0.5 kg 原地抬放](../../render/attempt_06/loaded_lift_clock.mp4) | 120 与 600 Hz 物理频率，腕指控制均为 120 Hz | 14.46 s，1× |
| [0.5 kg V7 带载一步](../../render/attempt_06/loaded_step_clock.mp4) | 120 与 600 Hz 物理频率下的同一 V7 目标 | 20.17 s，1× |

以 Blender 5.3 EEVEE 渲染，成片均为 1280 × 720、24 fps 的 H.264 MP4。逐帧回读烘焙 USD 的机器人和试件变换，以及对应的实测腕点和踝点，标记点最大重建误差为 1.970 µm。六段成片完整解码通过，清单记录帧数、时间、源轨迹和成片 SHA-256。[视频校验清单](../../render/attempt_06/validation.json) · [渲染入口](../../scripts/attempt_06/render_compare.py)

在仓库根目录运行。将 `$compareBlender` 设为本机 Blender 可执行文件，将 `$compareUsd` 设为独立 OpenUSD 26.11 的包目录。可用 `--cases short_forward` 只渲染指定对照，再用 `--excerpt 3.25 4.0` 试跑一段仿真时间。

```powershell
conda run --no-capture-output -n torch python scripts/attempt_06/render_compare.py --blender $compareBlender --openusd-path $compareUsd
```

## 复跑与数据

在已同意 NVIDIA Omniverse EULA 的 PowerShell 会话，从仓库根目录执行。实测环境为 Python 3.12.13、NumPy 2.3.1、SciPy 1.17.0、PyTorch 2.12.0+cu132、ONNX Runtime 1.26.0，以及上游对照所用的 MuJoCo 3.12.0。两套策略均在 CPU 推理。若冻结权重尚未下载，入口按固定版本获取文件并校验 SHA-256。`--output-dir` 使用新的目录。

```powershell
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$trialRoot = Join-Path $env:TEMP 'isaac06-replay'
conda run -n torch python scripts/attempt_06/policies.py --fetch-weights
conda run -n torch python scripts/attempt_06/upstream.py --output (Join-Path $trialRoot 'upstream')
conda run --no-capture-output -n torch python scripts/attempt_06/run.py --policy both --arm both --task stand forward --distance-m 0.3 --output-dir (Join-Path $trialRoot 'screen_200hz')
conda run --no-capture-output -n torch python scripts/attempt_06/run.py --policy wbc --arm both --task forward backward left right turn_left turn_right --output-dir (Join-Path $trialRoot 'wbc_suite_200hz')
conda run --no-capture-output -n torch python scripts/attempt_06/run.py --policy wbc --arm carry --task stand forward --distance-m 0.3 --physics-hz 600 --output-dir (Join-Path $trialRoot 'wbc_carry_screen_600hz')
conda run --no-capture-output -n torch python scripts/attempt_06/run.py --policy wbc --arm natural --task forward --distance-m 0.3 --disturbance-grid --output-dir (Join-Path $trialRoot 'wbc_short_grid_200hz/natural')
conda run --no-capture-output -n torch python scripts/attempt_06/run.py --policy wbc --arm carry --task forward stand --distance-m 0.3 --disturbance-grid --output-dir (Join-Path $trialRoot 'wbc_short_grid_200hz/carry')
conda run --no-capture-output -n torch python scripts/attempt_06/run.py --policy wbc --arm both --task turn_left turn_right --disturbance-grid --output-dir (Join-Path $trialRoot 'wbc_suite_grid_200hz')
Get-ChildItem -LiteralPath $trialRoot -Recurse -File -Filter 'joint_map.json' | ForEach-Object {
    conda run -n torch python scripts/attempt_06/verify.py $_.DirectoryName
}
```

`run.json` 记录试验条件，`joint_map.json` 记录具名映射和关节参数。`policy_trace.npz` 每 20 ms 记录观测、模式、速度命令、原始动作、请求和限幅后目标。`trace.npz` 逐物理步记录保持的指令、实际下发的关节目标、关节反馈、基座速度、足地法向力、接触链接及持件组的腕点参考和实测值。`verification.json` 从物理观测独立重算判定。

交付时确认 60 个原始回合的时间戳可读、严格递增且样本数与元数据相符，包含 4 个上游、50 个无载 PhysX 和 6 个带载基线。50 个无载回合的策略周期、具名关节反馈及实际目标均已通过对齐校验。单独从归档重算了 200 Hz WBC 持件短前行和 600 Hz WBC 持件站立，通过的短段读取 1,380 个物理样本和 344 个策略周期，失败的站立读取 14,891 个物理样本和 1,240 个策略周期，重新定位到 2.340 s 的首个速度超限和 24.818 s 的跌倒终止。[成功回读](../../data/attempt_06/runs/screen_200hz/wbc_carry_forward/verification.json) · [失败回读](../../data/attempt_06/runs/wbc_carry_screen_600hz/wbc_carry_stand/verification.json)

初次并行启动两个 Kit 时，筛选实例停在启动阶段，串行重启后获得完整筛选回合。V7 240 Hz 的原始档验收曾遇到 Conda 的临时文件锁，改用已激活 `torch` 环境的 Python 后读回成功。

12 个持件臂姿标称回合和 16 个持件扰动回合均通过几何检查。共逐步检查 99,911 个反馈姿态，每个姿态包含躯干和头部与两臂、双手之间的 56 对有效碰撞体，沿用库存肩部基线和 0.1 mm 容差。使用和实验五相同的独立 OpenUSD 环境及 FCL。先配置实验三的独立 OpenUSD 路径，再把要检查的持件姿态回合传给 `geometry_feedback.py`。[几何入口](../../scripts/attempt_06/geometry_feedback.py) · [独立 OpenUSD 安装说明](../attempt_03/report.md)

```powershell
$savedPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $env:TEMP 'isaac-attempt03-openusd'
    conda run -n torch python scripts/attempt_06/geometry_feedback.py (Join-Path $trialRoot 'screen_200hz/wbc_carry_forward')
} finally {
    $env:PYTHONPATH = $savedPythonPath
}
```

带载基线复跑保持腕指及原腿目标在 120 Hz 更新，分别用 1、2 或 5 个物理子步得到 120、240 或 600 Hz。下例为 600 Hz 原地，V7 配对使用 `data/attempt_05/runs/loaded_step_v7/target.json`。

```powershell
$baselineDir = Join-Path $trialRoot 'static_600hz'
conda run --no-capture-output -n torch python scripts/attempt_06/carry_baseline.py --physics-substeps 5 --target data/attempt_05/new_wrap_target.json --output-dir $baselineDir
conda run -n torch python scripts/attempt_05/verify.py $baselineDir
```

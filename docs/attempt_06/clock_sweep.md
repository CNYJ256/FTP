# 06-C · 物理步长与腕指时钟

同一 G1 自由基座和 0.5 kg 双杆试件下，比较物理步长如何影响冻结 WBC 站立与起停，以及腕指控制频率如何影响接触承托。本轮采用每组 30 s 无载站立、同一指令的无载 0.3 m 起停、14.4 s 原地抬放。无载时使用持件臂姿、50 Hz WBC 和开环速度命令。抬放时使用实验五的参考及原下肢控制。两类试验分别验证同一物理频率下的步态和物理抓握。

| 组 | PhysX | WBC | 抬放时腕指 |
| --- | ---: | ---: | ---: |
| A | 600 Hz | 50 Hz | 120 Hz |
| B | 200 Hz | 50 Hz | 100 Hz |
| C | 200 Hz | 50 Hz | 200 Hz |
| D | 400 Hz | 50 Hz | 100 Hz |
| E | 400 Hz | 50 Hz | 200 Hz |

B 与 C、D 与 E 在相同物理时钟对比腕指频率。B 与 D、C 与 E 在相同腕指频率对比物理步长。B/C 与 D/E 的两个无载任务分别复跑同一频率下的相同配置。A 是历史时钟对照，A 与 B 同时改变了两个频率。

抬放复用实验五冻结目标、地面与手部材料、库存驱动及碰撞体。试件质量 0.500 kg，两杆中心距 344 mm，初始杆高 860 mm。离散控制命令在每个控制时刻按目标文件中的物理秒数求值，腿和腰的参考角全程固定。关节角、基座位置和离地参考采用 PCHIP，基座四元数用 SLERP，阶段和支撑计划按最近已到关键帧取值。每个命令维持整数个物理子步。观测时间为步后时间，单位为 s。USD 世界 +X 向前、+Y 向左并沿试件初始杆轴、+Z 向上，四元数顺序 xyzw。脚底力滤波在每个物理步采用同一个 45 ms 时间常数，权重为 `1 - exp(-dt / 0.045)`。常值输入下一个控制周期内的合成权重对应其实际周期。原地抬放目标没有启用单步用的踝关节力反馈修正。

WBC 移植仍使用 USD 隐式限力位置驱动。上游 MuJoCo 使用每个物理步计算的显式 PD 力矩。两者的关节增益按弧度单位对齐，本地使用库存力矩上限，实际驱动和接触求解随物理步长改变。PhysX 的投影关节力可追踪总反馈，步后位置误差与速度计算的 PD 请求用于估计驱动需求和限幅比例。原实验记录两边足底均使用半径 5 mm 的碰撞球，左脚后球组的前后位置相差 30 mm。此次时钟对照固定库存足底球布置，故跨引擎差异仅用于解释复现边界。[驱动和足底布置核对](report.md)

PhysX CPU 回合使用 TGS，G1 articulation 为 32 次位置迭代和 1 次速度迭代。手和试件静／动摩擦系数为 0.6／0.5，每个形状的接触偏移为 1 mm，rest offset 为 0。地面静／动摩擦系数为 0.8／0.7，参数沿用实验五仿真假设。固定这些设置使时钟对照能比较同一套物理参数下的反馈变化。[B 组试件和求解器参数](../../data/attempt_06/clock_sweep/B/lift/run.json)

## 对照结果

| 组 | 30 s 站立 | 0.3 m 起停 | 原地抬放安全／任务／精度 | 45–55 mm 最长连续保持 |
| --- | --- | --- | --- | ---: |
| A | 24.818 s 跌倒 | 失败，前进 0.1452 m，误差 0.1548 m | 通过／通过／失败 | 1.2400 s |
| B | 通过 | 通过，前进 0.2076 m，误差 0.0924 m | 通过／通过／通过 | 2.8750 s |
| C | 通过 | 通过，前进 0.2076 m，误差 0.0924 m | 通过／通过／通过 | 3.0950 s |
| D | 失败，2.0025 s 速度越限 | 失败，前进 0.1958 m，误差 0.1042 m | 失败／失败／失败 | 3.0975 s |
| E | 失败，2.0025 s 速度越限 | 失败，前进 0.1958 m，误差 0.1042 m | 通过／通过／通过 | 3.0975 s |

同一物理频率的两次无载复跑，B/C 和 D/E 两对的 `trace.npz` 与 `policy_trace.npz` 分别具有相同的 SHA-256。D/E 站立持续 30 s，2.0025 s 的骨盆速度为 0.06425 m/s，超过 0.05 m/s；最后 1 s 速度峰值已降至 0.01081 m/s，双足支撑率为 100%。五组短起停均完成，停稳观测窗双足支撑率为 100%，A/D/E 的首次失败均是 6.9 s 时沿前进方向的终点误差超过 0.10 m。[15 回合验收及哈希](../../data/attempt_06/clock_sweep/summary.json)

## 首选配置

B 组采用 200 Hz 物理、50 Hz WBC、100 Hz 腕指。站立 30 s 共 6,000 个步后样本，2–30 s 的双足支撑率为 100%，骨盆平移峰值速度为 0.04795 m/s。开环起停实际向前 0.20759 m，离 0.30 m 目标差 0.09241 m，最后 1 s 的双足支撑率为 100%，平移峰值速度 0.02681 m/s。[站立](../../data/attempt_06/clock_sweep/B/wbc_carry_stand/verification.json) · [起停](../../data/attempt_06/clock_sweep/B/wbc_carry_forward/verification.json)

B 组试件以真实手杆接触承托。保持阶段箱底 49.566–55.024 mm，45–55 mm 内最长连续保持 2.875 s，箱体俯仰峰值 1.189°。合格保持窗内两手食指和中指全程承托，竖向合力均值 4.90506 N，最大杆向滑移 0.0084 mm。该保持窗从 6.125 s 开始；此前 5.905 s 的右手接触有一个 5 ms 采样缺口。C 组整个保持相双手接触均连续。B 组最后一次手杆接触在 10.775 s，释放后 0.5 s 窗内最大平移 0.0106 mm。B 组通过全部三级验收，后续采用其 100 Hz 腕指配置，C 组保留为 200 Hz 腕指对照。[原验收](../../data/attempt_06/clock_sweep/B/lift/verification.json) · [分级验收](../../data/attempt_06/clock_sweep/B/lift/acceptance.json)

A 组原地抬放的 `target.json`、`trace.npz` 和 `contacts.npz` 与原 600 Hz 归档逐文件 SHA-256 相同。A 组 WBC 站立在 2.340 s 首次超过平移速度上限，24.818 s 达跌倒阈值而提前结束，B 组 30 s 站立全部完成。A 组抬放的 45–55 mm 最长连续保持只有 1.240 s，起抬手对箱体质心绕世界 Y 的非地面接触力矩峰值绝对值 3.342 N·m，保持俯仰峰值 4.764°。B 组相应力矩峰值为 2.669 N·m。[A 组站立](../../data/attempt_06/clock_sweep/A/wbc_carry_stand/verification.json) · [A 组抬放](../../data/attempt_06/clock_sweep/A/lift/verification.json)

D 组即使在 45–55 mm 内保持 3.0975 s，5.9025 s 进入保持的首个样本也缺少左手接触。10.610 s 开手时，左食指末节撞到左竖带，原始接触法向力为 6.148 N，箱体当时绕 Y 俯仰 −2.410°。E 组保持 400 Hz 物理，仅将同一臂指参考的更新频率提升至 200 Hz。起抬手接触力矩由 D 的 3.566 N·m 降至 E 的 1.167 N·m，保持俯仰峰值由 2.074° 降至 1.303°，E 组完成无意外接触的释放。在 200 Hz 物理下，B→C 的相同调整也将起抬手接触力矩从 2.669 降至 1.203 N·m，45–55 mm 的连续窗口从 2.875 延长至 3.095 s，保持俯仰峰值从 1.189° 增至 1.339°。[D 组失效时刻与部件](../../data/attempt_06/clock_sweep/D/lift/verification.json) · [E 组抬放](../../data/attempt_06/clock_sweep/E/lift/verification.json) · [C 组抬放](../../data/attempt_06/clock_sweep/C/lift/verification.json)

起抬时，A/D 的右腕偏航步后 PD 请求峰值分别为 5.862／6.640 N·m，高于同一 5 N·m 上限，PhysX 投影关节反馈峰值为 5.001／4.883 N·m。B/C/E 起抬全关节的步后 PD 请求没有达到各自上限。A 组站立的右踝滚转在 16.985 s 出现 −53.110 N·m 请求，名义上限 50 N·m。B/C 与 D/E 的无载动作中，WBC 关节的步后 PD 请求没有达到名义上限。这些观测把限幅需求定位到具体关节和工况，驱动或碰撞参数的因果贡献需单项改动验证。[力矩峰值、相位与超限比例](../../data/attempt_06/clock_sweep/summary.json) · [试件接触力矩与开手接触](../../data/attempt_06/clock_sweep/lift_diagnostics.json)

## 复跑

从仓库根目录在已同意 NVIDIA Omniverse EULA 的会话执行。使用新的输出目录获得独立记录。

```powershell
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
conda run --no-capture-output -n torch python scripts/attempt_06/clock_sweep.py --output-dir data/attempt_06/clock_sweep_rerun
```

`--groups B` 单跑首选组。对已有原始轨迹用 `--verify-only` 重算验收、校验物理／策略周期、计算力矩与接触诊断。原始回合保留在各组的 `lift`、`wbc_carry_stand` 和 `wbc_carry_forward` 子目录。每个无载回合含实际策略观测、策略动作、关节目标和物理反馈。每个抬放回合含试件、关节目标、步后反馈及原始 PhysX 接触阵列。[原始回合](../../data/attempt_06/clock_sweep)

## 实测对照视频

A/B 双栏回放选取零速站立第 19.8–26.0 s 的片段，2 倍速播放，A 组跌倒后保留最后一个实测姿态。随后以原速回放两组完整的 14.4 s 抬放。成片为 1280×720、24 fps、423 帧，已逐帧解码并抽查站立、保持和撤手画面。[实测对照视频](../../render/attempt_06/followup/02_physical_clock.mp4) · [来源和编码核验](../../render/attempt_06/followup/clock_validation.json)

复跑时把 `$clockBlender`、`$clockUsd` 设为本机 Blender 和独立 OpenUSD 的路径，把 `$clockParts` 设为一个新的输出目录。

```powershell
conda run --no-capture-output -n torch python scripts/attempt_06/render_compare.py --blender $clockBlender --openusd-path $clockUsd --cases physical_clock_stand --excerpt 19.8 26.0 --output-dir $clockParts
conda run --no-capture-output -n torch python scripts/attempt_06/render_compare.py --blender $clockBlender --openusd-path $clockUsd --cases physical_clock_lift --output-dir $clockParts
$clockList = Join-Path $clockParts 'clock_concat.txt'
@("file 'physical_clock_stand_preview.mp4'", "file 'physical_clock_lift.mp4'") | Set-Content -Encoding ascii $clockList
ffmpeg -v error -nostdin -xerror -n -f concat -safe 1 -i $clockList -c copy -movflags +faststart (Join-Path $clockParts '02_physical_clock.mp4')
```

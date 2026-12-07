# 实验四 · 双 G1 碰撞约束与连续逆运动学修正

**续跑轨迹通过双机运动学验收。** 修正握点、撤手轨迹和前机右脚的一个落脚点，并采用经校准的腰部碰撞规则后，**0–252 s** 的有效区间覆盖完整动作。120 Hz 控制网格 **30,241/30,241** 个样本通过，抓放窗口以 480 Hz 加密复验。Isaac Sim 6.2 标准配置也通过物理步进和单机无载站立试验。[合格轨迹](../../data/attempt_04/accepted/reference_motion.npz) · [全程验收数据](../../data/attempt_04/accepted/validation.json) · [实验计划](plan.md)

初始 42 s 轨迹和后续失败对照均已归档。原轨迹在 **0.000 s** 出现躯干与腰部、肩部的碰撞外壳重叠，四只支撑脚最低碰撞球距地约 **2.994 mm**。初次连续逆解消除了局部腕跳和脚底悬空，保持期间仍出现指节穿箱和缺少对向接触。

## 固定条件

沿用实验三候选箱体路线、姿态时间表和双机分工。入户门 `d01` 与主卧门 `d02` 净宽图估为 0.83、0.81 m，门净高 2.0 m、墙高 2.4 m 为建模假设。包装按规格竖放为 1.02 × 0.75 × 1.79 m，标称重量 58 kg。沿用四个刚性提手、锚件及竖带的假设尺寸，箱底搬运高度 0.075 m。本轮使用右手 USD 世界系，图纸 Y 向下映射为 USD 负 Y，Z 向上。位置用 m，时间用 s，根及箱体偏航用 °，关节角用 rad。[实验三报告](../attempt_03/report.md) · [户型](../../data/attempt_01/floorplan.json) · [包装规格](../../data/attempt_01/sofa.json)

对照回放的 USD 可读，FFmpeg 解码了 1009 帧。独立复跑实验三三角面检查的 JSON 与归档 SHA-256 一致，为 `b3b65515026886b79251192c5c7686e03cf1b9964da54168f22c88108b0b52c9`。实验四从归档读取按名称索引的关节角和根位姿重建实际姿态，保留固定初值与连续逆解的短窗对照。[原回放](../../usd/attempt_03/dual_move.usdc) · [原三角面复核](../../data/attempt_03/surface_confirmation.json)

## 04-A　碰撞模型校准

选用 G1 原始 USD 的 `PhysX` 变体。单机 51 个启用形状包括 37 个凸网格、8 个足底球、4 个圆柱和 2 个盒。未被物理形状覆盖的刚体以可视凸包补充。每机检查 1,303 个自碰形状对，按刚体归属、固定连接、直接关节连接和资产明确过滤关系排除相应对。墙、门楣、包装与双机之间叠加物理、可视外廓。足底用半径 5 mm 的原始足底球。离线启用自碰检查，USD 的 pelvis 仍设为 `enabledSelfCollisions=false`。[规则、资产路径、局部变换及对照](../../data/attempt_04/collision_calibration.json)

| 检查 | 观测 |
| --- | --- |
| 首帧足壳与同侧小腿 | 前机左侧可视凸包净距 −29.742 mm，原始三角面有交叠。两侧物理球与小腿在 0 s 均净距 +35.544 mm。抓取窗口的踝活动范围内最小 +32.069 mm。用资产俯仰、侧倾全限位做 9 × 9 采样，最小 +26.012 mm。该部件对仍参加物理自碰检查。 |
| 首帧剩余自碰 | 两机各出现躯干与腰偏航部件的视觉补形重叠 −18.908 mm，以及躯干与左、右肩偏航部件的物理几何重叠 −12.018、−11.188 mm。续跑按完整 USD 路径复核了三份躯干可视网格，确认左右肩偏航与主躯干有原始三角面交叠，腰偏航与主躯干的三角面净距为 +2.467 mm。初次按网格短名复核时同名网格被覆盖，遗漏了主躯干。 |
| 主卧门阳性对照 | 原基线在 27.9375 s 检出右足壳与门垛 B 冲突 −62.242 mm，单用足部物理球约 −21.401 mm。缩短前机站距的基线在 28.000 s 检出右肩冲突 −60.684 mm。 |
| 主卧门分离对照 | 候选前机在 30.3125 s 与墙体距离 +185.623 mm，箱体在 30.375 s 的最小墙距为 +30.000 mm。 |

对同一条归档轨迹重算全部 **2,376** 个样本。每个几何类别在新旧规则下的碰撞采样数相同。两机各有 2,376 个自碰样本，前、后机各有 2,156、2,153 个非预期包装冲突样本。墙、门楣及两机相互碰撞各为零。新规则下自碰最深为 **19.087 mm**，在 1.791667 s 的躯干与腰偏航处。足底球全程最低仍距地 **2.986 mm**，在 37.604167 s。[新旧全程对照](../../data/attempt_04/collision_comparison.json) · [逐采样净距和碰撞](../../data/attempt_04/collision_comparison.npz)

## 04-B　连续逆解与接地

在下蹲抓取 **0.81–1.86 s** 和松手 **37.90–38.65 s** 两窗，从各自的相同前置姿态起算。保留两窗端点相邻的采样。逐关节的速度上限使用 USD 中 `physxJoint:maxJointVelocity`，从 °/s 换算到 rad/s。加速度限值按 0.10 s 从静止达到各关节速度上限推定，属于实验设定。用真实时间差计算区间速度，用相邻区间速度及其中点间隔计算加速度。握点、踝目标、支撑踝漂移各以 2 mm 为限。足底球的接地容差为 ±2 mm，摆动脚穿地容差为 2 mm。[逐关节上限与窗口统计](../../data/attempt_04/continuous_validation.json) · [具名窗口角度及目标](../../data/attempt_04/continuous_windows.npz)

| 对照 | 抓取窗 / 松手窗 |
| --- | --- |
| 旧固定初值 | 4 / 2 次相邻样本关节变化超过 20°。原支撑脚最低物理球仍悬空约 2.997 mm。 |
| 仅用前一时刻热启动 | 3 / 0 次超过 20°。 |
| 归档时间网格热启，加 0.020 m/rad 上一姿态软约束 | 0 / 0 次超过 20°。加速度仍有 2 / 1 个采样超限。 |
| 120 Hz 顺序求解，加 0.080 m/rad 上一姿态软约束及踝目标下移 3 mm | 从原生 120 Hz 网格以 PCHIP 插值至旧档采样时刻。最大关节变化 **14.070° / 3.272°**，速度峰 **5.89 / 2.74 rad/s**，加速度峰 **36.72 / 13.90 rad/s²**。逐关节在限值内。握点最大误差 **0.362 / 0.139 mm**，接地高度绝对峰 **0.018 / 0.014 mm**。原生网格的两窗也通过 B 项检查。 |

另将该配置沿原路线顺序求解至 42 s，只做关节、手脚位置和接地诊断。原生 120 Hz 的 5,041 个样本和重采样至归档时刻的 2,376 个样本均无超过 20° 的跳变或速度超限。膝关节加速度仍失败。在 120 Hz 网格上有 460 个超限区间，首次为 **23.525–23.542 s** 后机右膝约 **239.11 rad/s²**，峰值为 **35.408–35.425 s** 前机右膝 **767.44 rad/s²**，该关节限值为 **200 rad/s²**。归档网格有 346 个超限区间。整程的关节连续性约束仍未通过。[全程运动学诊断](../../data/attempt_04/continuous_course_validation.json)

## 04-C　四手握持

用实际姿态上的掌指可视凸包检查本手提手、竖带、箱体、锚件及其他提手。保持期须有属于对应指腹或掌面的一对相反接触面。允许的正间隙不超过 2.5 mm，指定接触面嵌入不超过 0.8 mm，法向余弦至少 0.8，面边距至少 0.3 mm，握点误差不超过 2 mm。禁碰对容差为 0.1 mm。用独立布置的末指几何校准判定，对向间隙 +0.600/+0.672 mm 时通过，约 8 mm 的悬空间隙未通过。另用归档张手、穿带及释放姿态复验。[标定与握持对照](../../data/attempt_04/grasp_validation.json)

| 对照姿态 | 观测 |
| --- | --- |
| 固定初值、原闭合时序 | 四手共同通过 7/19 个关键采样。1.333333 s 前机右中指末节穿入本侧竖带 0.294 mm，原始三角面也检出相交。1.86 s 四手仍未形成对向接触。 |
| 改手指时序 | 前、后机分别在 1.55–1.76 s、1.65–1.86 s 闭手，在 37.90–38.15 s 先张手。四手共同通过 4/19 个关键采样。1.30 s 已有 10.424 mm 穿带，38.30 s 原有 6.380 mm 的净距变为 3.822 mm 穿透。 |
| B 的 120 Hz 局部候选，原生网格 | 抓取 68/131、松手 55/94 个采样四手通过。首次失败在 **1.358333 s**，前机左右中指末节穿对应竖带 **0.504 / 0.609 mm**，原始三角面均确认相交。 |
| 同一候选，按旧档时刻读回 | 抓取 17/32、松手 23/40 个采样四手通过。1.45 s 前机左右中指末节穿带 9.571、9.568 mm。1.86 s 四手均缺少对向接触，中指近节穿箱 18.162–18.167 mm，均有原始三角面交叠。37.90 s 四手仍未通过，38.65 s 已全部分离，最小净距 +44.238 mm。 |

四手检查读取 B 存储的具名关节角，由原 Course 重建根与箱体位姿，再用正运动学重建掌指。各组 B 候选在保持期均未达到对向接触条件。[连续逆解握持读回](../../data/attempt_04/grasp_continuous.json)

在 **1.86 s** 另固定前机右手握点和指关节，筛选 588 个腕朝向，对其中 8 个做精检和手臂逆解。8 个均未形成对向接触。有一组实际握点误差约 **0.001 mm**，掌壳仍穿条约 **22 mm**。原姿中指近节沿包装法向的投影宽约 **58.77 mm**，提手到竖带的开口深约 **28 mm**，两锚件内间距约 **105 mm**。这些结果覆盖已测构型和朝向范围。[腕朝向对照](../../data/attempt_04/grasp_orientation.json)

## 04-D　全程归档读回

局部修正未在同一动作上同时通过 B、C。D 采用实验三的 0–42 s 候选作为全程对照，用新碰撞规则、握持验收和真实时间差重新判定。该对照固定关节角、箱体路线和支撑事件。通过 USD 正运动学用具名角度重建四手及双机双脚，并以 24 Hz、归档网格、归档追加关键事件的网格和 120 Hz 控制周期评估。控制复查对位置与关节角使用线性插值，对偏航先展开再线性插值，阶段及支撑标签来自原时间表。加密依据为阶段、接触事件、中心位移及偏航。指尖扫掠和净距递归二分、平足着地点滑移以及全程修正候选的联合验收留待局部动作合格后开展。

| 时间网格 | 综合通过 | 四手检查失败数 | 最小墙距，箱体 / 前机 / 后机 |
| --- | --- | --- | --- |
| 24 Hz | 0/1,009 | 886 | 30.000 / 91.159 / 48.544 mm |
| 原归档 | 0/2,376 | 2,156 | 30.000 / 91.134 / 48.544 mm |
| 原归档加接触事件 | 0/2,378 | 2,158 | 30.000 / 91.134 / 48.544 mm |
| 120 Hz 控制周期 | 0/5,041 | 4,430 | 30.000 / 91.138 / 48.467 mm |

四组网格合计检查 **6,387 个独立姿态**。归档加事件网格最短间隔 **12.184 μs**，120 Hz 控制周期为 **8.333 ms**。各组均在首帧失败，定位为前机躯干与腰偏航外壳重叠 **18.908 mm**。120 Hz 网格的原动作仍有 18 个速度超限区间和 514 个加速度超限区间，速度峰为 **38.542–38.550 s** 前机右腕偏航 **47.42 rad/s**，加速度峰为 **38.533–38.550 s** 前机右腕俯仰 **6,538.49 rad/s²**。同网格的握点、踝目标和支撑踝漂移的最大位置误差为 **0.149、0.834、0.094 mm**。[全程判定与差分统计](../../data/attempt_04/validation.json)

两机及箱体在四组网格均完整越过两个门洞的内侧，墙、门楣和机间碰撞数为零。归档网格上最后通过入户门、主卧门的物体均为后机，分别发生于 **10.3125 s** 和 **32.2083 s**。箱体终态平面误差、偏航误差和箱底高度均为 0，松手权重归零，前后机距包装分别为 **449.00 mm** 和 **354.92 mm**。这些结果描述归档轨迹的几何通行与终态，综合验收仍由首帧和抓持、接地及关节检查判定。[原动作 USD 回放](../../usd/attempt_03/dual_move.usdc)

`reference_motion.npz` 保存原归档的 2,376 个时刻，每机 43 个具名关节，以及箱体、根位姿、手脚目标及重建值、接触标签、差分、净距和逐采样判定。读回核对了哈希、字段形状、严格递增时间、有限姿态、标签与源姿态。四手及脚踝正运动学坐标与原归档最大差分别为 **1.78 × 10⁻¹⁵ m** 和 **8.88 × 10⁻¹⁶ m**。文件记录 `first_failure_time_s=0.0`、`task_passed=False`、`validated_time_range_s=[NaN, NaN]`。整段数据是脚本和逆运动学生成的运动学对照。[读回轨迹](../../data/attempt_04/reference_motion.npz)

## 动力学启动与单机无载站立

初次启动停在 NVIDIA Omniverse EULA。同意后，当前安装的标准 `isaacsim.exp.base.python.kit` 仍缺少 `isaacsim.anim.robot.schema`。改用只加载 Kit 循环、USD 和 PhysX 的无界面配置。Isaac Sim **6.2.0**、PhysX **110.4.4** 成功执行 **36** 个 **1/120 s** 步进。边长 0.2 m 的方块由中心高 0.5 m 落至 0.100000 m，Kit 正常退出。[启动日志](../../data/attempt_04/physics_startup.log) · [最小启动配置](../../scripts/attempt_04/physics_headless.kit)

**单台 G1 无载站立通过。** 从原始资产加载自由基座，选 `PhysX` 变体和原始 43 路力模式位置驱动，保留资产禁用自碰的设置。取归档 0 s 前机的具名角为初值和恒定关节目标，基座高度下移 3 mm 至 0.744 m，按地面物理球对齐。平地静摩擦 0.8、动摩擦 0.7、恢复系数 0，为实验假设。重力为 9.81 m/s²。按 **120 Hz** 步进 **3 s**，采样从第一个物理步开始，共 **360** 点。接触统计从 0.25 s 起计算。[试验脚本](../../scripts/attempt_04/standing.py)

| 预定判定 | PhysX 观测 |
| --- | --- |
| 基座倾角 ≤ 5°，高度相对初值偏差 ≤ 50 mm | 最大倾角 **0.231°**，发生于 0.183 s。高度范围 **0.743773–0.743939 m**，末态水平漂移 **0.619 mm**。 |
| 各关节跟踪误差 ≤ 10° | 最大误差 **0.224°**，发生于 0.050 s 的右拇指第 1 关节。 |
| 0.25 s 以后至少 95% 采样双脚各有 ≥ 10 N 向上法向力 | **100%**，左右脚平均法向力分别为 **166.88、168.98 N**。 |
| 记录关节力矩 | 实测投影关节力矩最大绝对值约 **22.00 N·m**（右膝，0.0167 s）。按原始驱动增益、目标及实测状态重建的限幅 PD 估计峰值约 **22.38 N·m**（右膝，0.0083 s）。 |

站立数据保存目标角度、实解关节状态、基座位姿、脚地法向力、PhysX 投影关节力矩和驱动力矩估计，可用于实验五的无载初始化。此轮动力学结果覆盖一台 G1、固定姿态、无载和上述地面条件。[站立统计](../../data/attempt_04/standing_validation.json) · [360 步原始数据](../../data/attempt_04/standing_trace.npz)

续跑为 `torch` 安装了与现有 Isaac Sim 匹配的三个 **6.2.0.0** 扩展缓存包 `isaacsim-extscache-kit`、`isaacsim-extscache-kit-sdk` 和 `isaacsim-extscache-physics`。安装后核对了 PyTorch **2.12.0+cu132** 和 TorchVision **0.27.0+cu132**。标准 `isaacsim.exp.base.python.kit` 实际加载了 `isaacsim.anim.robot.schema 0.1.1`，方块探针和三秒站立重复通过，两进程均返回 0。标准配置启用 Kit 的快速退出模式。最大倾角 **0.231°**、最大关节跟踪误差 **0.224°**，稳定期双脚接地率 **100%**。[NVIDIA 扩展缓存安装说明](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html) · [运行日志](../../data/attempt_04/physics_startup.log) · [标准配置站立数据](../../data/attempt_04/standard/standing_validation.json)

## 续跑对照

### 腰肩自碰

按完整 USD 路径复核后，首帧左右肩 yaw 的原始三角面确有交叠。采用保持原放松腕点的逆解重选初值，首帧两肩最小净距 **+1.942 mm**，腕点误差 **0.011 mm**。双机基座与足目标整体下移 3 mm 后，首帧足底球最低约 **−0.006 mm**。这一组首帧构型仍保留躯干与腰 yaw 补形的 **18.908 mm** 重叠。[首帧修正、原始三角面及阳性对照](../../data/attempt_04/collision_followup.json)

将腰 roll、pitch 的全部资产限位分成 **576 个闭角域**。在每个域内，均有一个原始腰部网格顶点始终位于原装躯干凸壳内部。采用实际关节轴的转动弦长上界后，最小内部余量 **16.487 mm**。把躯干源网格分成闭合组件凸壳，仅替换这一对的躯干侧时，首帧仍有 **7.689 mm** 和 **0.855 mm** 重叠。反向域证书说明，即使替换躯干侧，只要保留当前腰补形，仍至少有一处躯干表面顶点落在腰补形内。厂商同型号 URDF 的腰 yaw、roll 连杆均提供可视网格，未定义碰撞形状，对照中的腰凸壳来源于实验的外廓补形。[组件分解与证书](../../data/attempt_04/collision_followup_refine.json) · [Unitree 原始 URDF](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf)

双侧连通组件凸包仍在原姿重叠。随后对躯干与腰 yaw 的源表面分别封口，在首帧以体素保守包络证明实体分离，再用表面净距及实际关节轴转动弦长上界检查连续动作。腰 yaw、roll 为 0 且 pitch 在 **0–0.16 rad** 时，32 个闭区间全部取得正净距，最小下界 **1.085 mm**。运行时还核对实际 USD 刚体相对变换与具名角正运动学的一致性，超出证书条件即使用旧判定。该规则局限于这对内部几何，其他部件对和所有外部几何继续使用 04-A 判定。[双侧保守模型](../../data/attempt_04/collision_followup_dual.json) · [连续净距证书](../../data/attempt_04/collision_followup_waist_certificate.json)

### 踝与关节

将 B 的连续逆解和 3 mm 踝目标修正同步放慢 **3.70 倍**，把原 42 s 变为 **155.40 s**。箱体、双机、支撑及接触事件共用这个时钟。真实 120 Hz 网格的 **18,649** 个采样通过关节限位、相邻角变化、速度、加速度、跟踪和接地检查。控制网格的速度和加速度峰值分别为 **2.982 rad/s**、**125.47 rad/s²**。逐段解析检查 PCHIP 曲线二阶导数，最严关节为前机右膝，约 **193.54 rad/s²**，限值 **200 rad/s²**。该结果使用原掌点轨迹。[伸缩检查与时钟映射](../../data/attempt_04/continuous_followup.json)

### 四手握持

原腕局部握点 `(117, 0, 0) mm` 的内接球可在掌壳凸包内放到半径 **10.890 mm**。将该点按 ≤2 mm 误差对准横条中心时，横条半厚至少 5.5 mm，两者的凸体穿透下界 **14.390 mm**，所以仅改腕旋转或手指时序无法满足原判定。对照改用各手腕局部的夹持中心，并分别优化左右手指。提手、锚件和包带尺寸沿用原模型。1.86 s 前机右手食指、拇指的对向间隙为 **0.525 / 0.217 mm**，左手为 **0.505 / 0.037 mm**。原始三角面复核同样得到正净距。[右手求解与握点证明](../../data/attempt_04/grasp_followup_z.json) · [左拇指修正](../../data/attempt_04/grasp_followup_left.json)

前后机采用同一接近和释放过程。初版候选的 **5,463** 个 120 Hz 和关键事件姿态均通过四手几何检查。独立重建的 144 个抓放和过门代表姿态在这个候选上仍检出肩、肘、腕部自碰。另对精确持握腕姿做冗余逆解，1.86 s、2.95 s 都找到四臂分离的构型，所检臂部对最小净距分别为 **3.388 / 6.100 mm**。[全程四手摘要](../../data/attempt_04/grasp_followup_course.json) · [臂部逆解分支](../../data/attempt_04/grasp_followup_arm.json)

### 反向撤手候选

以前段短接近轨迹和食指修正作为起抓动作，把原钟 1.90–0.81 s 的上身姿态按箱体局部坐标转到终点并反向执行。撤手窗口为原钟 **37.90–38.65 s**，双机的支撑脚仍跟随原支撑目标，腿部按修正后的基座位姿重解。38.65 s 至前机撤离启动之间，基座平滑连接回原撤离姿态。箱体路线和门洞沿用原值，箱体、双机与事件统一放慢 **6 倍**至 **252 s**。控制周期仍为 **1/120 s**。该轨迹的 PCHIP 连续关节曲线经逐段解析检查，最严加速度为前机右膝 **71.36 rad/s²**，限值 **200 rad/s²**。独立前置检查的 275 个抓放及过门代表姿态均未检出全身碰撞或四手几何失败。[反向撤手生成入口](../../scripts/attempt_04/reverse_release.py)

首次全程复验只检出前机双脚碰撞。首个失败在新钟 **156.841667 s**，主卧门前对齐时左右足底球重叠 **0.225 mm**，120 Hz 控制网格最深 **8.582 mm**。将前机右脚的单次着地点沿 USD 负 Y 平移 **20 mm**，原钟 26.245–26.559 s 的支撑位置固定在新目标，前后两个摆动期以五次曲线接入和退出。按同一关节限位重解原钟 25.500–26.767 s 的右腿，箱体路线和支撑切换时刻沿用原计划。[改脚前全程结果](../../data/attempt_04/reverse_release_unshifted_validation.json) · [脚步修正入口](../../scripts/attempt_04/repair_stance.py)

### 最终全程验收

| 时间网格 | 综合通过 |
| --- | --- |
| 原生路径结点 | 5,041/5,041 |
| 24 Hz 对照 | 6,049/6,049 |
| 关键事件与抓放加密，抓放窗口 480 Hz | 20,140/20,140 |
| 120 Hz 控制网格 | 30,241/30,241 |

四组网格合计复核 **39,273** 个独立姿态，均未检出超容差的墙、门楣、地面、包装、双机相互碰撞或自碰。箱体最小墙距 **30.00 mm**，120 Hz 网格中前机和后机最小墙距分别为 **94.37 mm** 和 **58.83 mm**。原生网格最后通过两道门的物体均为后机，新钟时刻分别为 **61.65 s** 和 **193.25 s**。箱体终态平面位置、偏航及箱底高度误差均为零，两机最终距包装分别 **448.11 mm**、**354.33 mm**。[最终全程判定](../../data/attempt_04/accepted/validation.json)

120 Hz 网格的最大握点误差 **0.0066 mm**、踝点误差 **1.782 mm**、支撑踝漂移 **1.196 mm**，均低于 2 mm。平足支撑的球底投影中心漂移峰值 **0.837 mm**，转脚时的踝投影支点漂移峰值 **1.158 mm**，支撑期足底高度绝对峰值 **0.356 mm**。真实差分速度和加速度峰值分别为 **2.329 rad/s**、**55.91 rad/s²**，逐关节均在限值内。9 个抓放和过门代表姿态复核了实际掌指原始三角面，均未检出禁碰交叠。[脚步修正参数](../../data/attempt_04/stance_correction.json) · [掌指原始三角面复核](../../data/attempt_04/reverse_release_triangle_check.json)

最终 NPZ 保存 **5,041 × 2 × 43** 的具名关节角、原时和新时、支撑与接触事件、箱体和基座位姿、手脚目标及重建值。独立从正常入口重建源文件的 SHA-256 一致，并核对了最终 NPZ 的读回位置、时钟、判定和哈希。通过区间为 **[0, 252] s**，`task_passed=True`。双机结论覆盖所检几何、关节和时间网格的运动学参考。动力学实测覆盖标准 Kit 的单机无载站立。[合格运动学参考](../../data/attempt_04/accepted/reference_motion.npz)

## 双机搬运视频

成片使用合格的 0–252 s 双机运动学参考，以 6 倍速回放从就位、抓取、起抬、过两道门到箱体落地、松手和撤离的完整过程。后机在片中约 10.28 s 和 32.21 s 通过入户门和主卧门，箱体在 37.90 s 落地。回放使用 0.8 m 半高墙，USD 的 `/World/Cameras/Move` 为跟拍机位，`/World/Cameras/Overhead` 为俯视机位。[MP4 成片](../../render/attempt_04/dual_move.mp4) · [USD 回放](../../usd/attempt_04/dual_move.usdc) · [合格运动学参考](../../data/attempt_04/accepted/reference_motion.npz)

用 OpenUSD 26.11 打开回放场景并核对源 NPZ 哈希及资产引用。逐帧核对 1,009 个姿态的阶段标签、四个腕部握持标记和四个踝点，世界坐标最大差异低于 10⁻⁸ m。当前会话的 Isaac Sim 无界面采集停在 NVIDIA 许可提示，改用 Blender 5.3.0 EEVEE 从同一 USD 渲染。成片前目检了抓取、主卧门通行及落位松手三个样片。成片为 1280 × 720、24 fps 的 H.264 MP4，时长 42.041667 s，FFprobe 完整解码 1,009 帧。

从仓库根目录复跑。将 `$attempt04Blender` 设为 Blender 可执行文件的路径。样片可用 `--reuse-scene --excerpt 30 32.5 --video <样片路径>`，时间参数采用视频时间。[回放入口](../../scripts/attempt_04/render_replay.py) · [独立 OpenUSD 安装](../attempt_03/report.md#查看和复跑)

```powershell
$attempt04Usd = Join-Path $env:TEMP 'isaac-attempt03-openusd'
conda run --no-capture-output -n torch python scripts/attempt_04/render_replay.py --openusd-path $attempt04Usd --build-only
conda run --no-capture-output -n torch python scripts/attempt_04/render_replay.py --openusd-path $attempt04Usd --blender $attempt04Blender --reuse-scene
conda run --no-capture-output -n torch python scripts/attempt_04/render_replay.py --openusd-path $attempt04Usd --verify-only
```

## 复跑

Windows 下从仓库根目录在 Conda `torch` 中运行。离线检查使用 Python 3.12.13、独立 OpenUSD 26.11 及 python-fcl 0.7.0.11。[环境安装](../attempt_03/report.md#查看和复跑)

```powershell
$attempt04Usd = Join-Path $env:TEMP 'isaac-attempt03-openusd'
$attempt04SavedPath = $env:PYTHONPATH
$attempt04SavedBlas = $env:OPENBLAS_NUM_THREADS
try {
    $env:PYTHONPATH = $attempt04Usd
    $env:OPENBLAS_NUM_THREADS = '1'
    conda run -n torch python scripts/attempt_03/replay.py --openusd-path $attempt04Usd --verify-only
    conda run -n torch python scripts/attempt_03/surface_check.py --output (Join-Path $env:TEMP 'isaac-attempt04-baseline-surface.json')
    conda run --no-capture-output -n torch python scripts/attempt_04/collision.py --archive
    conda run --no-capture-output -n torch python scripts/attempt_04/continuous.py
    conda run --no-capture-output -n torch python scripts/attempt_04/continuous.py --full
    conda run --no-capture-output -n torch python scripts/attempt_04/grasp.py
    conda run --no-capture-output -n torch python scripts/attempt_04/grasp.py --windows data/attempt_04/continuous_windows.npz --output data/attempt_04/grasp_continuous.json
    conda run --no-capture-output -n torch python scripts/attempt_04/grasp_orientation.py
    conda run --no-capture-output -n torch python scripts/attempt_04/verify.py --workers 6
} finally {
    $env:PYTHONPATH = $attempt04SavedPath
    $env:OPENBLAS_NUM_THREADS = $attempt04SavedBlas
}
```

动力学入口使用 Isaac Sim 自带的 USD。以下命令用于已阅读并同意 NVIDIA Omniverse EULA 的当前 PowerShell 会话。

```powershell
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
conda run --no-capture-output -n torch python scripts/attempt_04/physics_smoke.py
conda run --no-capture-output -n torch python scripts/attempt_04/standing.py
```

在已设 EULA 的会话中可复走标准启动路径，站立输出写入独立目录。

```powershell
$env:ISAAC_ATTEMPT04_STANDARD_KIT = '1'
conda run --no-capture-output -n torch python scripts/attempt_04/physics_smoke.py
conda run --no-capture-output -n torch python scripts/attempt_04/standing.py --output-dir data/attempt_04/standard
```

已安装主程序的 `torch` 环境可单独补齐这三个扩展包。使用标准 Kit 入口前先恢复独立 OpenUSD 的 `PYTHONPATH`。

```powershell
$attempt04Python = (conda run -n torch python -c "import sys; print(sys.executable)").Trim()
conda run --no-capture-output -n torch uv pip install --python $attempt04Python --index https://pypi.nvidia.com --default-index https://pypi.org/simple --index-strategy unsafe-best-match --prerelease allow --no-deps 'isaacsim-extscache-kit==6.2.0.0' 'isaacsim-extscache-kit-sdk==6.2.0.0' 'isaacsim-extscache-physics==6.2.0.0'
```

复跑反向撤手对照时，使用仓库内已验证的首帧、四臂、短接近及腰部校准数据。全程验证会在输出目录同时写入 NPZ 与 JSON。

```powershell
$attempt04Usd = Join-Path $env:TEMP 'isaac-attempt03-openusd'
$attempt04Splice = Join-Path $env:TEMP 'isaac-attempt04-continuous-splice-course.npz'
$attempt04Reverse = Join-Path $env:TEMP 'isaac-attempt04-reverse-release.npz'
$attempt04Corrected = Join-Path $env:TEMP 'isaac-attempt04-stance-corrected.npz'
$attempt04SavedPath = $env:PYTHONPATH
$attempt04SavedBlas = $env:OPENBLAS_NUM_THREADS
try {
    $env:PYTHONPATH = $attempt04Usd
    $env:OPENBLAS_NUM_THREADS = '1'
    conda run --no-capture-output -n torch python scripts/attempt_04/continuous_followup_splice.py --course-hz 120 --minimum-time-scale 6 --approach-m 0.072 --release-m 0.028 --arm-calibration data/attempt_04/grasp_followup_arm.json --samples $attempt04Splice --output (Join-Path $env:TEMP 'isaac-attempt04-splice-course.json')
    conda run --no-capture-output -n torch python scripts/attempt_04/reverse_release.py $attempt04Splice --output $attempt04Reverse
    conda run --no-capture-output -n torch python scripts/attempt_04/repair_stance.py $attempt04Reverse --output $attempt04Corrected --offset-m 0.02
    conda run --no-capture-output -n torch python scripts/attempt_04/verify.py --motion $attempt04Corrected --output-dir data/attempt_04/accepted --time-scale 6 --control-hz 120 --contact-check-hz 480 --workers 12 --waist-certificate data/attempt_04/collision_followup_waist_certificate.json
    conda run --no-capture-output -n torch python scripts/attempt_04/grasp_followup_check.py $attempt04Corrected --time-scale 6 --output data/attempt_04/reverse_release_triangle_check.json
} finally {
    $env:PYTHONPATH = $attempt04SavedPath
    $env:OPENBLAS_NUM_THREADS = $attempt04SavedBlas
}
```

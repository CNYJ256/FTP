# 实验五报告 · 单台 G1 的 PhysX 轻载搬运

本轮检验自由基座 G1 能否用手与提手的接触抬起、保持、放下并释放 0.5 kg 试件。按计划先复跑无载基线，再用有载回合确认抓握和支撑。仿真步进、对照条件和通过阈值见[实验五计划](plan.md)。

在标准 Kit、120 Hz 物理步进和控制下，新提手包握原地抬放 **3/3 通过**。无载一步通过，使用同一质量与提手的带载一步、停稳、放下和释放也 **3/3 通过**。旧、新提手夹持对照分别为 0/3。在同样控制周期将物理步长减半后，原地抬放复验未达标。试采数据可从[原地抬放首回合](../../data/attempt_05/runs/new_wrap_0p5kg/run_01/trace.npz)读取。已验证的带载动作范围为本试件的原地抬放和一次支撑切换。

## 05-A 无载基线

Windows、Conda `torch`、Isaac Sim 6.2.0.0、`isaacsim.exp.base.python.kit` 和 PhysX CPU。重力为 9.81 m/s²，物理步长为 1/120 s。保留 G1 的自由基座、原始 `PhysX` 变体和 43 路资产自带的限力位置驱动。原始变体的物理自碰开关为关闭。地面静摩擦 0.8、动摩擦 0.7、恢复系数 0。

| 基线检查 | 实测 | 判定 |
| --- | --- | --- |
| 重力与方块落地 | 36 步，最终方块中心高度 0.100 m | 通过 |
| 站立基座倾角 | 0.231° 峰值，0.1833 s | ≤5°，通过 |
| 站立基座高度 | 相对初始 0.744 m 的最大偏差 0.227 mm | ≤50 mm，通过 |
| 站立关节跟踪 | 0.224° 峰值，0.0500 s，`right_hand_thumb_1_joint` | ≤10°，通过 |
| 双脚足地法向力 | 0.25–3.00 s 内双脚各 ≥10 N 的采样占比 100% | ≥95%，通过 |

[方块输出](../../data/attempt_05/baseline/physics_smoke.txt) · [站立判定](../../data/attempt_05/baseline/standing_validation.json) · [360 步站立记录](../../data/attempt_05/baseline/standing_trace.npz)

## 05-A 首次双手接触短测

试件原点设在双杆中点正下方的地面上，局部 +Y 沿横杆。双杆中心距 344 mm，初始离地 860 mm，单杆为 11 × 124 × 19 mm 的刚体盒形。新件的杆背至竖带净空为 100 mm，旧件名义净空为 28 mm。首轮摩擦参数为仿真假设，手形状和试件均取静摩擦 0.6、动摩擦 0.5、恢复系数 0，摩擦取平均，每形状接触偏移 1 mm、静止偏移 0。

PhysX 读回试件质量 0.500 kg，质心在试件局部 `(0, 0, 0.650)` m，主惯量为 `(0.038933, 0.033933, 0.008333)` kg·m²。惯量来自 0.20 × 0.40 × 0.88 m 的均质长方体估算。试件为单个动态复合刚体，机器人只有关节力模式驱动。实测使用 TGS，G1 构型的求解迭代数为 32 次位置、1 次速度，机器人总质量读回 34.236 kg。下发指令标记控制步起点，反馈标记物理步结束。手施于试件的合力由分开的各点法向冲量与切向摩擦锚冲量求和并除以物理步长得到。

首个包握目标共 87 个具名关节关键帧，双腕逆运动学均满足目标误差限值。以 0.5 kg 试件跑完 9.05 s，保存 1,086 个步进后观测和 42,574 条逐形状接触记录。接近阶段手与横杆分离。两侧拇指末节于 3.6917 s 首次测到杆接触，食指、中指从杆底产生的承托力均为 0 N。`close` 阶段试件提前抬离地面，箱底最高 9.26 mm。4.308–5.300 s 的短测保持段持续离地，箱底高度为 0.56–9.98 mm，双手对试件的竖向平均合力为 4.865 N。足底张量视图与逐点报告重建的法向力差异峰值为 0.000034 N。该回合验证了记录与接触方向，包握接触短测未通过。

[短测输入](../../data/attempt_05/runs/v1_contact_both/target.json) · [配置](../../data/attempt_05/runs/v1_contact_both/run.json) · [轨迹](../../data/attempt_05/runs/v1_contact_both/trace.npz) · [原始接触](../../data/attempt_05/runs/v1_contact_both/contacts.npz) · [回读验收](../../data/attempt_05/runs/v1_contact_both/verification.json)

第二版先将食指和中指抬到杆底，随后闭合拇指。目标腕姿依据首次实测的自由基座和指节姿态作了小量补偿。双手短测于 4.275 s 在试件受地面支撑时首次测到四指同步承托。左食指、中指的向上法向力分别为 0.841、0.822 N，右食指、中指分别为 0.601、0.613 N。短测保持的 120 个观测均有地面支撑，箱底与地面的距离偏差不足 0.002 mm。该段有间歇手杆接触，未观测到拇指防脱面的物理接触。张手前后均有分离姿态，包握承托短测通过。[第二版短测配置](../../data/attempt_05/runs/v2_contact_both/run.json) · [逐步记录](../../data/attempt_05/runs/v2_contact_both/trace.npz) · [回读验收](../../data/attempt_05/runs/v2_contact_both/verification.json)

冻结后的第三版又分别从单左手、单右手和双手回合独立复跑接近、闭合、短保持及退出。三个 1,224 步记录均通过回读，测得接地时的预定杆底承托及开手分离。[左手](../../data/attempt_05/runs/new_wrap_contact/left/verification.json) · [右手](../../data/attempt_05/runs/new_wrap_contact/right/verification.json) · [双手](../../data/attempt_05/runs/new_wrap_contact/both/verification.json)

## 05-B 首次原地短抬诊断

同一目标完成了一次 13.25 s 原地抬放诊断。箱底在指定保持阶段达到 49.90–62.77 mm，最长连续合格高度段为 7.342–8.025 s，共 0.683 s。该段双手平均竖向合力 4.900 N，试件重力为 4.905 N，左右沿杆滑移峰值分别为 0.0375、0.0321 mm。左右两只手都只有拇指接触，食指和中指承托力均为 0 N，两侧拇指也未在指定的防脱侧测到接触。双脚支持率 100%，脚部平面漂移峰值为 0.062 mm，最大基座倾角偏差 0.603°，最大关节误差 2.407°。9.508 s 开始张手时的上一观测仍无地面接触。10.225 s 检出左食指末节与左竖带的意外接触。该回合未通过短抬或释放。

[完整诊断输入](../../data/attempt_05/runs/v1_carry/target.json) · [1,590 步记录](../../data/attempt_05/runs/v1_carry/trace.npz) · [载荷、腕矩和饱和验收](../../data/attempt_05/runs/v1_carry/verification.json)

第二版完整回合跑完 14.40 s。保持阶段 372/372 个观测均同时测到四指向上承托，全程保持离地，无意外支撑。保持段平均竖向合力 4.898 N。箱底在该段为 43.61–47.89 mm，最长连续合格高度段只有 0.275 s，8.425 s 首次从该窗口跌出时的箱底高度为 44.93 mm。保持段的试件约有 1° 的 +Y 轴俯仰，最低角点因此额外降低约 1.8–3.4 mm。试件落地后张手，在 10.325–10.825 s 的释放观察窗中平面位移峰值 0.040 mm，高度偏差峰值 0.0023 mm。驱动、支撑和释放检查均通过，整回合仅因保持高度未通过。[第二版完整回合](../../data/attempt_05/runs/v2_carry/trace.npz) · [原始接触](../../data/attempt_05/runs/v2_carry/contacts.npz) · [回读验收](../../data/attempt_05/runs/v2_carry/verification.json)

第三版改用接近时避开躯干的肩部逆解分支，并把悬空阶段的腕部参考提高 6 mm，用于补偿实测柔顺与俯仰偏差。负载的标称离地目标仍为 50 mm，落地释放的腕部高度沿用未补偿值。该回合实测箱底为 49.33–53.94 mm，连续合格保持 3.092 s。保持段有 372/372 个观测同时测得四指承托，两手平均竖向力为左 2.519 N、右 2.378 N，合力误差 0.162%。同一保持段未测到拇指防脱面接触，下降末和落地阶段左右均有该面接触。报告结论覆盖四指承托和已执行过的动作范围。

### 冻结配置复验

0.5 kg 新提手包握在 120 Hz 控制和 120 Hz 物理步进下独立重置 **3/3 通过**。各回合用同一具名目标创建新的 USD 舞台和自由基座。三组 1,728 个观测及 82,726 条接触记录分别逐文件同哈希，验收从 NPZ 回读重算。双脚支撑率 100%，脚漂移峰值 0.059 mm，基座倾角峰值 0.538°，最大关节误差 0.851°。左右沿杆滑移分别为 0.010、0.011 mm。最高绝对腕关节投影力矩为右腕偏航 1.653 N·m，发生于 5.975 s，左侧为 −1.373 N·m。43 路驱动的未限幅 PD 估计均未触及各自限值。释放后的 0.5 s 内，试件平移峰值 0.055 mm，箱底高度偏差峰值 0.002 mm。

用正式回合的实际基座、43 路反馈和试件位姿重建全程 1,728 帧，最小意外试件净距 7.812 mm，发生于 10.217 s 左中指末节与左侧锚件之间。保持起始时从左右腕偏航轴到本侧杆中心的世界坐标力臂约为 `(159.20, 0.13, 35.50)` mm 和 `(159.22, 0.14, 35.47)` mm。抓握至张手期间左右肩偏航碰撞体与躯干的最小正净距 8.714 mm。站姿中库存肩部碰撞体重叠约 11–12 mm，过渡回到原站姿时复现，阈值内未扩大。实物仿真保留库存变体的自碰关闭设置。

[冻结目标](../../data/attempt_05/new_wrap_target.json) · [正式回合 1](../../data/attempt_05/runs/new_wrap_0p5kg/run_01/verification.json) · [回合 2](../../data/attempt_05/runs/new_wrap_0p5kg/run_02/verification.json) · [回合 3](../../data/attempt_05/runs/new_wrap_0p5kg/run_03/verification.json) · [回合 1 实际反馈几何](../../data/attempt_05/runs/new_wrap_0p5kg/run_01/feedback_geometry.json)

物理步长减半至 1/240 s，控制周期固定为 1/120 s。冻结目标的保持段箱底范围变为 36.28–55.10 mm，最大俯仰从约 1.13° 增至 6.94°，最长合格保持为 7.171–9.000 s，共 1.829 s。该窗口的平均竖向合力仍为 4.901 N。由逐点接触力对质心求矩，起抬期间绕 Y 轴的峰值绝对力矩由 0.297 增到 1.440 N·m，发生于 5.163 s。10.550 s 张手期间，原先倾斜的试件回正，左竖带碰到尚未撤走的左食指末节。本次步长敏感性复验不通过。[240 Hz 配置](../../data/attempt_05/runs/new_wrap_0p5kg_240hz/run.json) · [轨迹](../../data/attempt_05/runs/new_wrap_0p5kg_240hz/trace.npz) · [回读验收](../../data/attempt_05/runs/new_wrap_0p5kg_240hz/verification.json)

单列 240 Hz 调试回合将保持延长 1 s，落地后先将腕部后撤 65 mm、下撤 18 mm，再完全张开两根承托手指。连续合格保持增至 2.833 s，11.679 s 张手时右食指末节仍碰到右竖带，随后一帧试件失去地面接触，完整回合未通过。[调试输入](../../data/attempt_05/diagnostics/v4_240hz/new_wrap_target.json) · [回读验收](../../data/attempt_05/runs/new_wrap_v4_240hz/verification.json)

### 旧、新提手夹持对照

沿用实验四的食指和拇指闭合角，腕姿相对横杆绕局部 +Y 倾转 12°，使 860 mm 地面初态的两侧腕姿均可达。两种提手沿用同一夹持目标生成法、0.5 kg 质量属性、初态、时序、接触材料和有力矩上限的位置驱动。目标几何通过全程 120 Hz 检查，闭合、起抬、下降和张手加密至 240 Hz，每种单手或双手模式共 2,383 个样本，闭合关键帧可见食指上侧与拇指下侧的相向接触。双手路线的最小意外试件净距为 1.967 mm。[旧件几何](../../data/attempt_05/old_pinch_geometry.json) · [新件几何](../../data/attempt_05/new_pinch_geometry.json)

正式物理执行中，两组均在 5.908 s 的保持初帧低于 45 mm，直到保持结束均未进入允许高度范围。实际负载由左右拇指承托，保持段两组的食指均没有测到杆接触。两组均完成落地和释放。扭矩为 PhysX 关节投影，滑移和力矩的比较对应实际测得的构型。

| 0.5 kg 条件 | 通过回合 | 保持段箱底范围 | 左右杆向滑移峰值 | 左右腕偏航保持段峰值 |
| --- | --- | --- | --- | --- |
| 旧提手夹持目标 | 0/3 | 38.23–42.89 mm | 0.214 / 0.195 mm | +0.745 / −0.900 N·m（6.175 / 5.975 s） |
| 新提手夹持目标 | 0/3 | 38.27–42.97 mm | 0.202 / 0.193 mm | +0.747 / −0.900 N·m（6.183 / 5.967 s） |
| 新提手包握 | 3/3 | 49.33–53.94 mm | 0.010 / 0.011 mm | −1.373 / +1.653 N·m（5.975 / 5.975 s） |

旧、新夹持目标的右腕偏航在撤手阶段各有 0.142 s 连续达到 PD 估计限幅，约占完整回合 0.984%。右腕俯仰连续限幅最长分别为 0.050 s 和 0.025 s。逐关节时段、足漂、跟踪误差和力矩见每个回合的验收 JSON。两种夹持目标的物理回合都没有形成食指与拇指的相向夹持，因此本比较给出完整方案的执行差异，无法独立估计两指夹持与包握的性能差异。[旧件三个回合](../../data/attempt_05/runs/old_pinch_0p5kg/) · [新件三个回合](../../data/attempt_05/runs/new_pinch_0p5kg/)

实际闭合时，两侧拇指先后距杆约 2.90、4.48 mm，未建立夹持预紧。单独对照在 1 mm 离线嵌入限值内增加左右拇指末节闭合量，原腕臂指令、试件和时序固定。两种提手各复跑一次，保持段箱底分别为 38.88–43.69 mm 和 38.85–43.67 mm，保持期相向夹持的观测仍为 0。[预紧校准](../../data/attempt_05/diagnostics/pinch_thumb_preload/calibration.json) · [旧件诊断](../../data/attempt_05/diagnostics/pinch_thumb_preload/old_physics/verification.json) · [新件诊断](../../data/attempt_05/diagnostics/pinch_thumb_preload/new_physics/verification.json)

## 05-C 无载一步

第一版让机器人在 3 s 内向左转移支撑，再让右脚前移 60 mm，目标抬脚 30 mm。右脚向上法向力在 3.242 s 降至 8.75 N，低于计划双脚支撑的 10 N，3.275 s 右脚平面漂移越过 5 mm。4.008 s 切到计划左单足时，实测质心投影的 Y 为 162.9 mm，已越过左足底支撑区的外侧。4.175 s 基座倾角偏差越过 5°，4.917 s 触发跌倒终止，未记录到落脚。第二版卸载和摆腿时间更短，左移目标也相应减小。[首个无载步逐步记录](../../data/attempt_05/runs/unloaded_step_v1/trace.npz) · [验收和步态定位](../../data/attempt_05/runs/unloaded_step_v1/verification.json)

第二版摆腿时长 0.60 s，切到左单足时质心 Y 投影为 121.2 mm。右足接地后回弹，计划回到双脚支撑的采样均未稳定恢复，5.558 s 跌倒。第三版提前开始回移质心，并在摆动末段给右足 12 mm 的向下关节参考预量。3.983 s 测得右足着地，平面落脚误差 5.50 mm。着地后双脚达 10 N 的采样仅 7.27%，4.892 s 跌倒。[第二版](../../data/attempt_05/runs/unloaded_step_v2/verification.json) · [第三版](../../data/attempt_05/runs/unloaded_step_v3/verification.json)

后续分别改变躯干横滚反馈、落脚预蹲、迈步方向和初始站距，沿用 120 Hz 物理步进、库存 43 路限力驱动。每个回合的反馈控制与名义运动学目标均随具名指令和观测保存。下表的双支撑比例从第一次两脚法向力均达到 10 N 的落脚样本起计。

| 无载候选 | 落脚平面误差 | 落脚后的双脚支撑比例 | 实际终止 |
| --- | ---: | ---: | --- |
| 前迈一步并用踝横滚反馈 | 11.05 mm | 10.58% | 走完名义时序，最大倾角偏差 7.49° |
| 预蹲后落脚 | 7.93 mm | 5.88% | 4.708 s 跌倒 |
| 右脚向前 30 mm、向内 65 mm | 5.46 mm | 16.95% | 走完名义时序，左脚漂移 40.51 mm |
| 向内迈步加足高和基座横向反馈 | 6.26 mm | 11.29% | 走完名义时序，3.767 s 左脚漂移达 12.91 mm |
| 初始两踝横向间距 150 mm | 4.99 mm | 37.80% | 走完名义时序，4.075 s 右脚降至 9.25 N |
| 窄站距，补偿右足落脚横滚和俯仰 | 5.66 mm | 89.43% | 走完名义时序，仍有 26/246 帧右脚低于 10 N |
| 同一落脚补偿，加入双足法向载荷配平 | **5.50 mm** | **100%** | **通过** |

[踝反馈](../../data/attempt_05/runs/unloaded_step_balance/verification.json) · [预蹲](../../data/attempt_05/runs/unloaded_step_crouch/verification.json) · [内收](../../data/attempt_05/runs/unloaded_step_inward/verification.json) · [内收反馈](../../data/attempt_05/runs/unloaded_step_inward_feedback/verification.json) · [窄站距](../../data/attempt_05/runs/unloaded_step_narrow/verification.json)

窄站距候选的右脚先以内前角点接地。按回读角度给右踝关节补偿横滚和俯仰后，两个足底在落脚后的合格支撑率从 37.80% 提升到 89.43%。再将两脚法向力低通滤波，用当前目标的横向载荷配平量向两膝施加方向相反的小幅位置修正，并用同侧髋和踝抵消一阶俯仰变化。最终无载回合右脚在 3.658 s 落地，左单足窗口支撑率和落脚后双支撑率均为 100%。步态目标为右足前移 45 mm、向内移动 15 mm，摆动抬高 16 mm，卸载时另加 3 mm 离地量。对 684 个实际反馈姿态的几何复查通过。[仅踝补偿](../../data/attempt_05/runs/unloaded_step_flat_landing/verification.json) · [无载通过回合输入](../../data/attempt_05/runs/unloaded_step_flat_feedback/target.json) · [轨迹](../../data/attempt_05/runs/unloaded_step_flat_feedback/trace.npz) · [验收](../../data/attempt_05/runs/unloaded_step_flat_feedback/verification.json) · [实际反馈几何](../../data/attempt_05/runs/unloaded_step_flat_feedback/feedback_geometry.json)

### 0.5 kg 带载一步

首回合把已验证的无载下肢程序拼接到 0.5 kg 的冻结包握保持段并从窄站距起始。带载保持阶段箱底为 49.38–53.74 mm。直接沿用无载下肢程序时，计划落脚时刻的合成质心 Y 达 125.8 mm，越过左足外缘约 25 mm，左足仅外缘承载。12.667 s 左手失去杆接触，12.917 s 试件接地，13.500 s 跌倒。[首个带载回合](../../data/attempt_05/runs/loaded_step_v1/verification.json)

第二版把负载质量和持件姿态计入离线质心估算，调整摆步时骨盆前后目标。右脚于 12.658 s 着地，落脚误差 10.27 mm，左单足窗口仍 100% 有支撑。落脚后右足未连续承重，双支撑合格比例只有 10.11%。12.708 s 右手失去杆接触，随后出现提前接地和滑移，14.875 s 在下降初段跌倒。[第二个带载回合](../../data/attempt_05/runs/loaded_step_v2/verification.json)

较早、较大幅度的向内回移又使右脚抢先接地。第三版落脚时合成质心 Y 为 31.4 mm，左脚在计划单足段末失去支撑，14.442 s 跌倒。第四版将名义支撑质心 Y 定为 62.5 mm，在摆腿中启动 15% 的回移。第四版完成全部 20.1 s，右足落脚误差 8.11 mm，左单足支撑率 100%，落脚后的双支撑合格比例 97.65%。带载迈步期间箱底最低 22.15 mm，左右沿杆滑移分别不超过 0.50、0.45 mm。该回合仍在 12.650 s 首次测到手杆接触中断，15.467 s 下降时右中指末节碰到右锚件，16.092 s 张手时右手再次碰到横杆。[第三版](../../data/attempt_05/runs/loaded_step_v3/verification.json) · [第四版](../../data/attempt_05/runs/loaded_step_v4/verification.json)

第五、六版暂时加大拇指闭合量，并给右腕做横移和提前下移补偿。第六版消除了张手后再次触杆，下降时仍碰到右锚件，而且落地阶段左脚漂移达到 5.44 mm。第七版冻结迈步的下肢参考，改对食指与中指近节施加短时 0.009 rad 预量。下降末右腕向外补偿 6 mm，张手前向下补偿 3 mm，足载配平持续到释放结束。[第五版](../../data/attempt_05/runs/loaded_step_v5/verification.json) · [第六版](../../data/attempt_05/runs/loaded_step_v6/verification.json) · [第七版输入](../../data/attempt_05/runs/loaded_step_v7/target.json)

第七版在 12.658 s 完成落脚，平面误差 **8.06 mm**。单足窗口左脚支撑率 100%，落脚后的双支撑合格比例 **98.21%**，全程按计划支撑的比例 99.33%。左、右支撑脚漂移峰值为 1.08、2.76 mm，基座倾角、基座高度和关节误差的峰值分别为 2.89°、1.66 mm、2.57°。左右腕偏航的投影力矩绝对值峰值为 2.34、2.07 N·m，均出现在落脚后的回移阶段，驱动 PD 估计未达到限幅。带载移动的 684 个样本中，箱底为 **23.88–53.10 mm**，沿杆滑移峰值左 0.906 mm、右 0.852 mm。试件于 16.375 s 持续脱离手部，随后 0.50 s 内保持地面支撑，平面位移峰值 0.0103 mm，高度偏差峰值 0.0019 mm。[第七版动力学与回读](../../data/attempt_05/runs/loaded_step_v7/verification.json)

带载移动按计划检查试件持续离地和滑移，并用向上手力合计与几何净距核对握持。落脚前后手上的载荷交替，左手有 7 帧、右手有 5 帧没有法向接触冲量，没有两手同时卸载的采样。整个迈步和停稳期间，向上合力最低 0.264 N、均值 4.904 N。即使在单手卸载期间，重建的最近允许指面距本侧杆左 ≤0.460 mm、右 ≤0.016 mm，均在沿用的 3 mm 几何边界内。释放观察从双手最后一次有力接触后的持续分离开始。全程 2,412 个实际姿态的几何检查通过，最小意外试件净距为 1.055 mm，发生于 15.733 s 的左食指末节与左锚件之间。[第七版真实反馈几何](../../data/attempt_05/runs/loaded_step_v7/feedback_geometry.json)

冻结该目标后用正式入口独立重置三次，每轮读回 2,412 个逐步观测和 124,065 条接触记录，三次均通过。三轮的目标、轨迹及原始接触文件分别与通过几何复查的第七版同哈希。输入可由 `step.py`、`step_landing.py` 与 `step_grip.py` 依次重建，全部 187 个具名关键帧与冻结输入一致。[正式回合 1](../../data/attempt_05/runs/loaded_step_0p5kg/run_01/verification.json) · [回合 2](../../data/attempt_05/runs/loaded_step_0p5kg/run_02/verification.json) · [回合 3](../../data/attempt_05/runs/loaded_step_0p5kg/run_03/verification.json)

### 七版带载一步回放

用 `loaded_step_v1` 至 `loaded_step_v7` 的 PhysX 反馈重建 43 路关节、基座和试件位姿。七段均采用同一机位，按实测时间以 1280 × 720、24 fps 输出 H.264 MP4。每段保留第一帧与最后一帧实测观测，画面标注仿真时间、动作阶段及该回合验收结果。表中时刻为仿真终点，视频时长包含最后一帧的显示时间。

| 视频 | 仿真终点 | 实测结果 |
| --- | ---: | --- |
| [第 1 版](../../render/attempt_05/loaded_step_v1.mp4) | 13.500 s | 换支撑后失握，跌倒终止 |
| [第 2 版](../../render/attempt_05/loaded_step_v2.mp4) | 14.875 s | 落脚后双脚支撑未恢复，跌倒终止 |
| [第 3 版](../../render/attempt_05/loaded_step_v3.mp4) | 14.442 s | 右脚提前接地，未能停稳后跌倒 |
| [第 4 版](../../render/attempt_05/loaded_step_v4.mp4) | 20.100 s | 完成时序，下降时碰到锚件 |
| [第 5 版](../../render/attempt_05/loaded_step_v5.mp4) | 20.100 s | 完成时序，仍有锚件接触和足底漂移 |
| [第 6 版](../../render/attempt_05/loaded_step_v6.mp4) | 20.100 s | 完成时序，仍有锚件接触和足底漂移 |
| [第 7 版](../../render/attempt_05/loaded_step_v7.mp4) | 20.100 s | 带载一步、放下和释放通过 |

以 Blender 5.3 EEVEE 离线渲染。生成过程中逐帧回读基座、试件、两腕和两踝的位置，FFprobe 完整解码检查每段交付视频。[源轨迹哈希和视频校验记录](../../render/attempt_05/validation.json)

```powershell
$attempt05Usd = Join-Path $env:TEMP 'isaac-attempt03-openusd'
conda run --no-capture-output -n torch python scripts/attempt_05/render_replay.py --blender $attempt05Blender --openusd-path $attempt05Usd
```

将 `$attempt05Blender` 指向 Blender 可执行文件，FFmpeg 和 FFprobe 需在 `PATH` 中。附加 `--versions 7` 可独立复跑第 7 版。

## 复跑无载基线

从仓库根目录运行。已阅读并同意 NVIDIA Omniverse EULA 时，在当前 PowerShell 会话按[实验四的标准 Kit 启动说明](../attempt_04/report.md#复跑)设置 `OMNI_KIT_ACCEPT_EULA`。

```powershell
$env:ISAAC_ATTEMPT04_STANDARD_KIT = '1'
$attempt05Baseline = Join-Path $env:TEMP 'isaac-attempt05-baseline'
conda run --no-capture-output -n torch python scripts/attempt_04/physics_smoke.py
conda run --no-capture-output -n torch python scripts/attempt_04/standing.py --output-dir $attempt05Baseline
```

### 抓握、原地抬放与对照

以下示例使用仓库中的冻结目标，输出独立到临时目录。每个有 `run.json` 的回合目录同时包含 `trace.npz`、`contacts.npz`、`target.json`。验收脚本从保存数据重算时钟、指令与观测对齐，并逐步用原始接触事件核对手杆及足地聚合力。需要将物理未达标作为进程失败时加 `--require-pass`。

```powershell
$attempt05Output = Join-Path $env:TEMP 'isaac-attempt05-replay'
conda run --no-capture-output -n torch python scripts/attempt_05/carry.py --mode contact --contact-side all --output-dir (Join-Path $attempt05Output 'contact')
conda run --no-capture-output -n torch python scripts/attempt_05/carry.py --repeats 3 --output-dir (Join-Path $attempt05Output 'new-wrap')
conda run --no-capture-output -n torch python scripts/attempt_05/carry.py --geometry old --grip pinch --repeats 3 --output-dir (Join-Path $attempt05Output 'old-pinch')
conda run --no-capture-output -n torch python scripts/attempt_05/carry.py --geometry new --grip pinch --repeats 3 --output-dir (Join-Path $attempt05Output 'new-pinch')
conda run --no-capture-output -n torch python scripts/attempt_05/carry.py --physics-substeps 2 --output-dir (Join-Path $attempt05Output 'wrap-240hz')
conda run --no-capture-output -n torch python scripts/attempt_05/verify.py (Join-Path $attempt05Output 'new-wrap/run_01') --require-pass
```

离线目标与几何检查使用[实验四的独立 OpenUSD 环境](../attempt_04/report.md#复跑)。运行后恢复 `PYTHONPATH`，再启动标准 Kit。无载一步的历史回合可以直接使用各自保存的 `target.json` 从 `carry.py --mode unloaded` 入口复跑。

```powershell
$attempt05Output = Join-Path $env:TEMP 'isaac-attempt05-replay'
$attempt05PreviousPath = $env:PYTHONPATH
$attempt05PreviousBlas = $env:OPENBLAS_NUM_THREADS
try {
    $env:PYTHONPATH = Join-Path $env:TEMP 'isaac-attempt03-openusd'
    $env:OPENBLAS_NUM_THREADS = '1'
    conda run --no-capture-output -n torch python scripts/attempt_05/grasp.py --sweep --output-dir $attempt05Output
    conda run --no-capture-output -n torch python scripts/attempt_05/pinch.py --geometry old --sweep-hz 120 --output-dir $attempt05Output
    conda run --no-capture-output -n torch python scripts/attempt_05/pinch.py --geometry new --sweep-hz 120 --output-dir $attempt05Output
    conda run --no-capture-output -n torch python scripts/attempt_05/grasp.py --trace-dir (Join-Path $attempt05Output 'new-wrap/run_01')
} finally {
    $env:PYTHONPATH = $attempt05PreviousPath
    $env:OPENBLAS_NUM_THREADS = $attempt05PreviousBlas
}
```

### 无载和带载一步

用正式通过的目标从仓库根目录复跑。每次 `--repeats 3` 都从新的舞台重置，写入 `run_01` 到 `run_03`。改变 `--output-dir` 可保留已有回合。

```powershell
$attempt05Output = Join-Path $env:TEMP 'isaac-attempt05-replay'
conda run --no-capture-output -n torch python scripts/attempt_05/carry.py --mode unloaded --target data/attempt_05/runs/unloaded_step_flat_feedback/target.json --output-dir (Join-Path $attempt05Output 'unloaded-step')
conda run --no-capture-output -n torch python scripts/attempt_05/carry.py --target data/attempt_05/runs/loaded_step_v7/target.json --repeats 3 --output-dir (Join-Path $attempt05Output 'loaded-step')
conda run --no-capture-output -n torch python scripts/attempt_05/verify.py (Join-Path $attempt05Output 'unloaded-step') --require-pass
Get-ChildItem -Directory (Join-Path $attempt05Output 'loaded-step') | ForEach-Object {
    conda run --no-capture-output -n torch python scripts/attempt_05/verify.py $_.FullName --require-pass
}
```

使用同一独立 OpenUSD 环境可重生带载目标。以归档的每轮实测回合为比较基准。

```powershell
conda run --no-capture-output -n torch python scripts/attempt_05/step.py (Join-Path $attempt05Output 'loaded-nominal.json') --profile narrow --support-y-m 0.0625 --early-recenter 0.15 --carry-base data/attempt_05/new_wrap_target.json
conda run --no-capture-output -n torch python scripts/attempt_05/step_landing.py (Join-Path $attempt05Output 'loaded-nominal.json') (Join-Path $attempt05Output 'loaded-feet.json') --balance-load
conda run --no-capture-output -n torch python scripts/attempt_05/step_grip.py (Join-Path $attempt05Output 'loaded-feet.json') (Join-Path $attempt05Output 'loaded-final.json')
conda run --no-capture-output -n torch python scripts/attempt_05/grasp.py --trace-dir (Join-Path $attempt05Output 'loaded-step/run_01')
```

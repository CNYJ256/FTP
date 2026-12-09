# 实验六分级验收与归档复核

日期：2026-12-09。新增 `acceptance.json` / `acceptance_loaded.json` 是独立复核结果；原始 `verification.json`、轨迹、接触记录和 `run.json` 均保留。

## 06-A 冻结阈值

06-A 阈值采用 `plan01.md` 的分级建议。对带载回合分别判断安全、基础任务和精度：

| 层级 | 通过条件 |
| --- | --- |
| 安全 | 不跌倒；无机器人非足触地；无试件意外接触；试件在稳定保持、接管和搬运阶段不接地；手杆滑移 ≤5 mm。起抬过渡允许试件尚未离地。 |
| 基础任务 | 安全通过；箱底离地 ≥30 mm 且双手有支撑的连续保持 ≥2 s；完整落地、张手、撤手及释放后观测。 |
| 精度 | 基础任务通过；箱底 45–55 mm 连续 ≥2 s；保持段试件俯仰绝对值 ≤2°；最大手杆滑移 ≤1 mm。 |

俯仰定义为试件 `box_quaternion_xyzw` 在保持段按 SciPy `xyz` 欧拉分解得到的 Y 角绝对值峰值；不能用机器人基座倾角代替。实测 600 Hz 原地抬放的试件保持段俯仰为 **4.7643°**，而基座倾角峰值为 0.4769°；其安全与基础任务通过，精度未通过。45–55 mm 高度窗连续 1.2417 s，小于 2 s。此前混用基座角度的临时结果已更正。

## 归档复核范围与结果

从仓库根目录以 Conda `torch` 环境重算了 `data/attempt_06/runs/` 中 **56 个**有 `run.json` 与物理反馈轨迹的回合，包括原地及 V7 带载基线、200 Hz 筛选、200 Hz 套件与扰动网格。带载回合从原始 `trace.npz` 和 `contacts.npz` 重建。无载步态从反馈重算站立、行走、转向、停稳及策略时钟对齐。每个目录新写 `acceptance.json`，旧 `verification.json` 未覆盖。

此外回读了 4 个上游 MuJoCo 对照。宇树与 WBC 均无归档安全失败，WBC 的站立与短前进通过任务和策略映射精度，宇树两个回合均未通过停稳。上游回合保存 50 Hz 的策略采样和仿真期间的非足触地判定，缺少逐接触对原始记录。[MuJoCo 参考记录](../../data/attempt_06/upstream)

```powershell
conda run -n torch python scripts/attempt_06/acceptance.py data/attempt_06/runs
```

| 数据类别 | 安全通过 | 任务通过 | 精度通过 | 核对结果 |
| --- | ---: | ---: | ---: | --- |
| 带载原地/单步基线，6 回合 | 3 | 3 | 2 | 120 Hz 原地与 V7 通过三级；600 Hz 原地只未达精度；240 Hz 原地/V7及600 Hz V7未过安全层。 |
| 其余无载步态/持件姿态，50 回合 | 49 | 30 | 30 | 共 30 个全层通过；19 个安全通过但任务/精度未通过；1 个 600 Hz 持件站立回合跌倒/提前终止。 |
| **合计** | **52** | **33** | **32** | 通过层级按嵌套条件统计。 |

无载回合的“精度”沿用无载步态验收器全部指标（终点、横向偏差、转向、停稳、腕部误差等），不表示搬运精度。未携带动态试件的 50 回合不用于判断抓握、脱手、试件轨迹或释放性能。

主要历史差异：基线 `baseline_static_600hz` 的旧 `verification.json` 仍为失败，因为其 45–55 mm 精度保持仅 1.24 s；新的分级结果为 safety=true、task=true、precision=false。起抬过程的早期接地属于试件仍由地面支撑的过渡，安全离地条件从稳定 `hold` 阶段起判。240 Hz 与 600 Hz V7 的安全失败沿用物理反馈中的失败记录，见相应目录 `acceptance.json`。

## 字幕分级用法

视频字幕应显示最高通过等级，并把未通过层级的首个具体原因与时间写出来；不要把基础任务通过改写成“全项通过”。例如：

- 安全失败：`安全未通过｜10.55 s 食指与试件非允许部件接触`
- 安全通过、任务失败：`安全通过｜基础任务未完成｜保持 1.24 s / 需要 2.00 s`
- 基础任务通过、精度失败：`基础任务通过｜精度未通过｜试件俯仰 4.76° / 限值 2°`
- 全层通过：`安全通过 · 基础任务通过 · 精度通过`

字幕应从本回合的 `acceptance.json`（或新带载控制器回合的 `acceptance_loaded.json`）读取等级与 `first_failure`，并用首失败阶段/时刻、实测值和冻结阈值生成原因。建议将安全失败置于最高优先级；否则显示任务层首失败；任务通过但精度未过时显示精度指标。实验视频的底层反馈仍由实际归档轨迹重建。

## D 阶段双腕屏查复核

以 `loaded_verify.py --profile D` 对 `upper_body/screen_r02`、`screen_r03` 与 `withdrawal_r04` 已落盘回合复核。r02 的 fixed 在 `open_timeout` 结束，其余 height/level/dynamic/waist 均以 `hold_timeout` 结束；height、level、dynamic、waist 在保持段先越过 5 mm 滑移线（约 6.19–6.25 s，5.12–5.51 mm）。

r03 的 fixed/height/level 完成基础任务但精度未过；dynamic 在 withdraw 的 13.605 s 检出肩部与躯干库存几何重叠，净距 −12.154 mm，低于 −12.135 mm 下限，因此安全层未通过；waist 在 lower 阶段 9.99 s 的滑移峰值为 5.0011 mm，略超 5 mm 安全线。r04 的 fixed/dynamic 完成基础任务，waist 同样因 5.0011 mm 在 lower 阶段未过安全层。D 屏查反映不同上肢设定与回撤轨迹的已归档表现，不代表所有配置都已通过动态搬运。

## E/F 接管矩阵与导航归档

`handover/screen_r01` 的 E1 unloaded 已完成，基础验收通过；其精度列为 false 是因为该无载回合没有试件高度、试件俯仰与手杆滑移证据。E3 balance 3 s 在 9.985 s handover 时首次超过 5 mm 滑移阈值（5.361 mm），随后 `handover_timeout`，没有进入平衡保持。E5/E6 short walk 和 `nominal_1m` 的首个同类失败也是 9.985 s handover 滑移越限；名义 1 m 回合因此在行走前超时，终点距离不作结论。E2 direct 与 E4 balance 10 s 在 open 阶段分别于 16.545 s、30.240 s 报告意外试件接触。

接管证据同时核对了 15 路动作名到归档关节名的映射、policy trace 的 blend 与物理反馈 blend、以及每周期实际下发角与反馈 drive target。E1 映射/下发对齐通过；E3 与 1 m 回合最大 blend 为 1.0，最大下发角回读差 0 rad。足侧切换使用 200 Hz 的左右脚 PhysX 法向力，单足 ≥10 N 且对侧 <10 N 的区间至少持续 40 ms 才计作一次单侧支撑；忽略双足/无支撑间隙后合并同侧区间，再计算左右交替次数。E3 与 1 m 档均记录 13 次支撑侧切换，但试件接管期先失稳，不能据此称搬运成功。F 还检查箱体全程二维位移、末秒双足支撑率、停放释放后的完整观察窗；被 handover 阻断的 1 m 档末秒双足率为 51%，低于 95%。

普通导航归档 `navigation/tuning_suite/wbc_carry_forward` 的开环/持件姿态基准经独立验收，安全、任务、控制精度均通过；5 m 终点误差为 46.18 mm，峰值横向偏差 51.62 mm。其 `acceptance.json` 没有试件动态接触或搬运指标，不能代替 E/F 带载回合。

## 新带载验收入口

```powershell
conda run -n torch python scripts/attempt_06/loaded_verify.py <回合目录> --profile auto
```

`auto` 将静态 loaded_run 判为 D；距离约 1 m 的完整搬运判为 F；其余 WBC 与 unloaded 回合判为 E。返回值统一采用 `safety_passed`、`task_passed`、`precision_passed`、`first_failure`；同时包含完整度、接触对、原始策略权重哈希、关节映射与 alpha/实际下发目标对齐、以及物理步级左右足支撑切换证据。该入口验收 `loaded_run.py` 数据格式，不替代实验五格式归档的 `acceptance.py`。

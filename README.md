# Isaac Sim 家具搬运实验

## 当前进度与后续规划

实验五在 PhysX 中以单台自由基座 G1 搬运 0.5 kg 试件。在 120 Hz 物理与控制步进下，新提手包握的原地抬放与带载一步各通过 3 次独立重置。原地保持时箱底为 49.33–53.94 mm，持续 3.09 s。带载右足落脚误差 8.06 mm，沿杆滑移峰值 0.91 mm。两组夹持对照和物理步长减半复验均未通过。配置、逐步数据及失败定位见[实验五报告](docs/attempt_05/report.md)和[实验计划](docs/attempt_05/plan.md)。

实验六首轮在同一 PhysX 场景比较两套冻结步态。NVIDIA Decoupled WBC 在无试件的持件臂姿下通过 30 秒站立、0.3 米起停及标称双向转身。长程平移未达轨迹误差阈值，宇树步态未通过短段停止验收。0.5 kg 试件在 600 Hz 物理与 120 Hz 腕指控制下仅连续合格保持 1.24 秒，带载试验停在步态接管前的基线检查。[实验六报告](docs/attempt_06/report.md) · [六段实测对照视频](docs/attempt_06/report.md#对照视频) · [原始数据与判定](data/attempt_06/runs) · [实验计划和后续路线](docs/attempt_06/plan.md)

实验六后续已完成 60 个历史回合的分级验收、80 个无载闭环导航回合的判定和 15 个时钟对照回合。单台 G1 已用冻结 WBC 驱动带载交替迈步。0.5 kg 试件的 1 m 搬运尚未同时满足零意外接触与终点误差 ≤100 mm，完整扰动验收未完成。[后续收尾报告和复跑记录](docs/attempt_06/followup.md) · [后续研究计划](docs/attempt_06/plan01.md)

实验七完成 19 个开发回合和 20 组预留配对。标称条件下，44 mm 腕部前移参考阈值方案降低了释放冲量峰值，仍触发意外接触门槛。预留条件下，零残差和候选均为 0/20 通过 F。40 个预留回合在接近阶段都超出了库存肩部重叠限，只有 3 组走到释放，候选在这 3 组的实际退腕补偿均为零。本轮结论限于冻结腿腰控制下的腕指释放残差。[实验七报告和复跑](docs/attempt_07/report.md) · [配对判定](data/attempt_07/paired_summary.json)

| 后续实验（待开展） | 要验证的问题 | 晋级依据 |
| --- | --- | --- |
| **08　单机连续搬运** | 把接近、抓取、起抬、行走、转向、落位和释放连成一个物理回合。 | 从多个起点自主完成任务，按阶段定位失败。 |
| **09　双机协同** | 两台 G1 在开阔地共同抬起、移动并放下轻载长件。 | 实测两端受力、起落同步误差和握持稳定性。 |
| **10　完整户型** | 沿实验四路线先验证两个门洞，再执行双机全程。 | 从实际反馈复查最小净距、碰撞和落位误差。 |

动力学搬运从明确质量的轻载物体起步。原沙发包装规格为 **58 kg**，悬空时即使双机四手理想均分，每手也需承担约 **14.5 kg** 的静载。厂商给出的 G1 与 G1 EDU 臂部最大负载分别约为 2 kg 和 3 kg，且受姿态影响。若目标仍是搬运原重量包装，应另行设计并验证承重方式。[包装规格](data/attempt_01/sofa.json) · [Unitree G1 产品参数](https://www.unitree.com/g1/)

## 实验一的单机搬运演示

第一次尝试（`attempt_01`）演示 Unitree G1 在入户门外双手抓起沙发包装，进门后随箱体转向，穿过客厅进入主卧，最后放下箱体并退开。场景使用 0.8 m 半高墙和固定抓点，步态由 Python 脚本驱动。

![G1 通过入户门后和包装箱一起转向](docs/attempt_01/figures/entry_turn.png)

## 第一次尝试的结果

| 验收项 | 结果 |
|---|---|
| 场景回放 | 包装依次穿过 0.83 m 的入户门和 0.81 m 的主卧门，最后在主卧落位。 |
| 入户转向 | G1 的双脚越过门垛后，和箱体在成片第 16.25–19.45 秒一起转向 90°。 |
| 墙体碰撞 | 对全片 1,200 帧做几何检查，G1 的检查范围包含腿和脚。未检出碰墙，箱体与 G1 到墙体的最小净距分别约 3.0 cm 和 4.4 cm。 |
| 视频规格 | 1280 × 720，24 fps，1,200 帧，50 秒。 |

这次实验验证的是给定户型下的运动学回放和几何净空。实机承载、抓持稳定性及步态平衡需要单独验证。[实验报告](docs/attempt_01/report.md)

## 查看交付物

| 位置 | 内容 |
|---|---|
| [`docs/attempt_01`](docs/attempt_01) | 实验报告、计划和复跑记录。 |
| [`scripts/attempt_01`](scripts/attempt_01) | 户型生成、G1 姿态、碰撞检查、渲染和视频编码。 |
| [`data/attempt_01`](data/attempt_01) | 户型与产品规格、路线 JSON 和 G1 资产。 |
| [`usd/attempt_01`](usd/attempt_01) | [完整搬运场景](usd/attempt_01/furniture_move.usdc)、户型和包装单独回放。 |
| [`render/attempt_01`](render/attempt_01) | [50 秒成片](render/attempt_01/furniture_move.mp4)、[主卧门样片](render/attempt_01/bedroom_preview.mp4)和 [G1 首帧](render/attempt_01/smoke_g1.png)。 |

在 Isaac Sim 中打开完整搬运场景，选择相机 `/World/Cameras/Move`，从第 0 帧播放。复制场景时保留 `usd/attempt_01` 与 `data/attempt_01` 的相对目录结构。

## 复跑

本机使用 Windows、Isaac Sim 6.2.0、Conda `torch`、Python 3.12.13 和 RTX 5070 Ti Laptop。先在 `torch` 环境按实验计划安装依赖，并确认 FFmpeg 和 FFprobe 在 `PATH` 中。[安装说明](docs/attempt_01/plan.md)

在仓库根目录校验现有成片：

```powershell
conda run -n torch python scripts/attempt_01/encode_move.py --verify-only
```

重建场景和成片：

```powershell
conda run -n torch python scripts/attempt_01/build_apartment.py
conda run -n torch python scripts/attempt_01/render_move.py
conda run -n torch python scripts/attempt_01/encode_move.py
```

逐帧 PNG 由渲染脚本生成，写入 `render/attempt_01/frames` 或 `render/attempt_01/preview_frames`。Git 忽略这些可重建的工作目录。文档所用截图随文档提交。

## 实验二的入户样片

两台 Unitree G1 一前一后，从门外同层地面将竖放的沙发包装抬高 7.5 cm。前机面向箱体倒步牵引，后机从箱尾推扶，两台机器人随箱体通过入户门并完成 90° 转向。样片使用原户型和 0.8 m 半高墙。[14 秒样片](render/attempt_02/dual_entry.mp4) · [USD 回放](usd/attempt_02/dual_entry.usdc)

样片为 960 × 540、24 fps，共 336 帧。逐帧检查均无碰墙，箱体、前机、后机的最小墙距分别为 3.8、10.9、9.6 cm。[实验二报告](docs/attempt_02/report.md)

USD 从第 0 帧播放。`/World/Cameras/Move` 用于观看起抬和过门，`/World/Cameras/Overhead` 用于俯视检查站位和轨迹。在完成首版相同的 Isaac Sim 环境配置后，从仓库根目录运行以下命令，可重建 USD、逐帧检查箱体及两台 G1 的墙体净距，再渲染和校验 MP4。

```powershell
conda run -n torch python scripts/attempt_02/preview.py
```

## 实验三的全流程验证

双 G1 候选轨迹沿用实验二的入户动作，调整主卧门前的箱体路线，再进入主卧落位、松手并分步退开。调整消除了基线前机与主卧门垛的冲突。完整候选仍检出机器人自身相交、手与竖向绑带相交及腕关节突变，未通过实验三验收。[实验三报告与复跑](docs/attempt_03/report.md) · [MP4](render/attempt_03/dual_move.mp4) · [USD](usd/attempt_03/dual_move.usdc) · [运动学参考轨迹](data/attempt_03/reference_motion.npz)

## 实验四的双机搬运验证

两台 G1 沿实验三的路线完成抓取、起抬、通过入户门和主卧门、放下箱体、松手和撤离。252 s 轨迹通过全程运动学验收，120 Hz 检查网格的 30,241 个样本全部合格。[42 秒成片（6 倍速）](render/attempt_04/dual_move.mp4) · [USD 回放](usd/attempt_04/dual_move.usdc) · [运动学参考轨迹](data/attempt_04/accepted/reference_motion.npz)

受原提手净空限制，四只手均采用拇指与食指夹持横杆。本轮动力学实测覆盖单台 G1 的 3 s 无载站立，新提手和带载抓握从实验五开始验证。[实验四报告](docs/attempt_04/report.md) · [实验四计划](docs/attempt_04/plan.md)

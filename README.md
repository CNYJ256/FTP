# Isaac Sim 家具搬运实验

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

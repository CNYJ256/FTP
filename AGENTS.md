# Isaac Sim 家具搬运实验

在 Windows 上用 NVIDIA Isaac Sim 6.2.0 演示 Unitree G1 搬运沙发。机器人抓起包装，在入户后转向，穿过客厅和主卧门，放下包装并退开。第一次尝试归档在各目录的 `attempt_01` 子目录。成片已验收为 1280 × 720、24 fps、1,200 帧、50 秒。

## 项目入口

| 目录 | 内容 |
|---|---|
| [docs/attempt_01](docs/attempt_01) | [实验计划、复跑命令和验收](docs/attempt_01/plan.md) · [实验报告](docs/attempt_01/report.md) |
| [scripts/attempt_01](scripts/attempt_01) | 户型生成、G1 动作与碰撞检查、渲染和视频编码 |
| [data/attempt_01](data/attempt_01) | 户型图和规格原件、输入 JSON、三维路线和本地 G1 资产 |
| [usd/attempt_01](usd/attempt_01) | 户型、包装回放和[完整搬运场景](usd/attempt_01/furniture_move.usdc) |
| [render/attempt_01](render/attempt_01) | [成片](render/attempt_01/furniture_move.mp4)、主卧门样片、G1 首帧和编码所用的 PNG 序列 |

## 复跑环境

从仓库根目录工作。项目 Python 使用现成的 Conda **`torch`** 环境，命令行和自动化脚本都用同一个入口。

```powershell
Set-Location D:\repos\isaac
conda run -n torch python -c "import sys, torch; print(sys.executable, torch.__version__, torch.cuda.is_available())"
conda run -n torch python scripts/attempt_01/encode_move.py --verify-only
```

本机实测为 Python 3.12.13、PyTorch 2.12.0+cu132、CUDA 可用，GPU 为 RTX 5070 Ti Laptop 12 GB。FFmpeg、FFprobe 已在 PATH。安装和完整复跑步骤见[实验计划](docs/attempt_01/plan.md)。移动或复制完整场景时保留 `usd/attempt_01` 和 `data/attempt_01` 的相对位置。

## 工作方式

这是实验原型。优先写能跑的短脚本，每次解决一个画面问题。抓取用固定抓点，步态用脚本，灯光和材质从简。能从现有 JSON 或样片判断的选择直接做，看到问题就调整并重跑。进度用生成物路径、复跑命令和实际画面说明。一个阶段跑通后接着做下一段。

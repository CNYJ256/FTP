# 第一次尝试

首版在 Windows 的 **Conda `torch` 环境**中使用 **Isaac Sim 6.2.0、Python 脚本动画和 FFmpeg**。成片定为 **50 秒、1280 × 720、24 fps**，场景采用 **0.8 m 半高墙、敞顶、门洞全高敞开**。[NVIDIA 6.2.0 正式版](https://github.com/isaac-sim/IsaacSim/releases/tag/v6.2.0)

## 阶段与时间分配

| 阶段 | 排期 | 要完成的事 | 完成标志 |
|---|---|---|---|
| 1. 安装与试渲染 | 第 1 天上午 | 安装 Isaac Sim，加载 G1，输出测试图 | 得到一张有地面、灯光和机器人的 PNG |
| 2. 户型建模 | 第 1 天下午 | 从现有 JSON 生成地板、半高墙、门洞和路线 | 俯视图能与现有二维图对齐 |
| 3. 家具路线回放 | 第 2 天上午 | 复用二维路线并调整入户后转向 | 包装从入户门外进入主卧，终点朝向正确 |
| 4. 人形机器人搬运 | 第 2 天下午至第 3 天结束 | 完成抓取、抬升、迈步、过门、放下和退出 | 双手跟住包装，过门和转弯动作连续 |
| 5. 镜头与渲染 | 第 4 天上午 | 确定镜头、检查试片，输出完整图像序列 | 得到 1,200 张连续画面 |
| 6. 编码与交付 | 第 4 天下午 | 合成 MP4，检查成片，整理场景与脚本 | 视频可播放，脚本可重跑 |

## 第 1 天：安装 Isaac Sim，搭好户型

**1. 安装并验证渲染链路。** 在现有 `torch` 环境安装 Windows 版 Isaac Sim 6.2.0。发布包将 PyTorch 和 TorchVision 分别锁在 2.11.0 和 0.26.0。本机用已有的 `uv` 覆盖这两项版本，保留 PyTorch 2.12.0+cu132 和 TorchVision 0.27.0+cu132。项目的 [渲染体验配置](../../scripts/attempt_01/furniture_render.kit) 仅加载采集所需的扩展，首次启动从 NVIDIA 注册表按需获取。[官方 Python 安装步骤](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html)

```powershell
Set-Location D:\repos\isaac
$isaacPython = (conda run -n torch python -c "import sys; print(sys.executable)").Trim()
$isaacOverrides = Join-Path $env:TEMP 'isaac-620-torch-override.txt'
@('torch==2.12.0+cu132', 'torchvision==0.27.0+cu132') | Set-Content -LiteralPath $isaacOverrides -Encoding ascii
conda run -n torch uv pip install --python $isaacPython --default-index https://pypi.org/simple --index https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease allow --overrides $isaacOverrides 'isaacsim[all]==6.2.0.0'
conda run -n torch python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

编写首帧脚本 `scripts/attempt_01/smoke_g1.py`，通过 `conda run -n torch python scripts/attempt_01/smoke_g1.py` 启动。在场景中加地面和环境光，从官方机器人资产加载 `Unitree/G1/g1.usd`，放一台斜上方相机，输出 `render/attempt_01/smoke_g1.png`。先试 **1280 × 720**。本机显存 12 GB，调动作时可降到 960 × 540。[G1 官方资产](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_humanoid.html)

**2. 从已有数据生成半高墙。** 采用本仓库已经复算过的沙发案例。这里的户型带墙厚和门洞净开口，路线文件保存了家具中心与朝向，可以直接接到三维脚本。[户型 JSON](../../data/attempt_01/floorplan.json) · [家具 JSON](../../data/attempt_01/sofa.json) · [二维路线关键帧](../../data/attempt_01/baseline_waypoints.json) · [原始户型图](../../data/attempt_01/plan.pdf) · [产品规格原件](../../data/attempt_01/sofa.pdf)

- 场景采用米制、Z 轴向上。平面坐标映射为 `(x, -y, z)`，平面角度同步取反，保证户型和转弯方向一致。
- 铺一块覆盖户型和门外起点的地板。复用现有墙体、门垛轮廓，统一拉高 **0.8 m**。入户门 `d01` 留 **0.83 m** 净宽，主卧门 `d02` 留 **0.81 m** 净宽。
- 地面叠加搬运路线，标出起点、两道门和终点。保存为 `usd/attempt_01/apartment.usda`，从正上方核对一次。到这里，第一个可展示成果就完成了。

## 第 2～3 天：先跑通包装，再加入机器人

**3. 把现有路线变成三维动画。** 沙发包装采用长轴朝上的姿态，地面占用 **1.02 × 0.75 m**，高 **1.79 m**。三维路线基于二维复算结果，采用 11 个带时间的姿态，全程约 **13.52 m**。先只播放包装，核对它依次通过 `d01`、`d02`，并在主卧转到原图的 90° 朝向。[三维路线关键帧](../../data/attempt_01/g1_carry_route.json)

**4. 让 G1 完成抓、搬、放。** 这是整个计划中占时最多的一段。先在入户门外调好抓起和放下，再接上整条路线。

| 动作 | 脚本做法 |
|---|---|
| 接近与抓取 | 在包装靠机器人一面的腰部高度设两个抓点。G1 走到箱前，屈膝、伸手，用双臂逆运动学让左右手腕分别对准抓点。 |
| 抬升 | 双手就位后，建立手腕与包装的固定相对姿态，在约 1 秒内将包装抬高 **0.10 m**。 |
| 行走与转弯 | 搬运期间由包装路线驱动机器人站位。双手持续跟随抓点，双脚按移动距离交替迈步。包装方向与移动方向不一致的路段使用侧步。 |
| 过门 | 通过入户门后继续直送，待双脚进门后再沿走廊边走边转 90°。G1 保持原抓点，转到包装后方。走出狭长段后将包装回正，以窄边通过主卧门。碰撞检查覆盖包装和 G1 实际姿态的各部件网格凸包，按墙高裁切并投影，接触时标亮对应墙段。 |
| 放下与退出 | 到达终点后先降低包装，落地后解除手部绑定，机器人收手并后退一步。 |

这一步有个对成片影响很大的细节：**包装朝向和移动方向要分开处理。** 你的路线里有包装保持 0°、中心却沿另一方向移动的路段。如果让机器人始终面向行进方向，手会绕箱体滑动。用包装姿态控制上身和双手，用移动方向控制脚步，就能保留原路线。

## 第 4 天：布镜头、渲染、交付

**5. 用三个镜头讲清楚整次搬运。**

| 成片时间 | 画面 |
|---|---|
| 0～3 秒 | 正俯视全景，显示户型、入户门、主卧和完整路线 |
| 3～8 秒 | 门外斜侧近景，拍清 G1 接近、双手就位和包装离地 |
| 8～43 秒 | 斜上方跟拍搬运。经过两道门时让门垛、箱体和机器人同时入画 |
| 43～50 秒 | 主卧落位、松手、后退，最后切回俯视看终点 |

先渲染**主卧门前后 3 秒**的小样。这一段能同时检查手有没有滑开、墙有没有挡住镜头、转弯是否自然。满意后，用 Isaac Sim 的 Replicator 按固定时间步读取相机 RGB，每隔 `1/24` 秒输出一张 PNG，命名为 `frame_00000.png` 到 `frame_01199.png`。[NVIDIA 逐帧采集示例](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/replicator_tutorials/tutorial_replicator_getting_started.html)

**6. 合成 MP4。** 本机已经有 FFmpeg、FFprobe 和 `libx264` 编码器。将帧存到项目的 `render\attempt_01\frames` 后，从项目目录运行：

```powershell
ffmpeg -framerate 24 -start_number 0 -i "render\attempt_01\frames\frame_%05d.png" -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "render\attempt_01\furniture_move.mp4"

ffprobe -v error -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,nb_frames,duration -of default=noprint_wrappers=1 "render\attempt_01\furniture_move.mp4"
```

最终交付 `render/attempt_01/furniture_move.mp4`、带户型和镜头的 USD 场景，以及带输入 JSON 的 Python 生成与渲染脚本。统一通过 `conda run -n torch python` 运行项目脚本。验收时核对 **1280 × 720、24 fps、1,200 帧、50 秒**，再回看**抓起、过入户门、转入主卧、落地松手**四个动作。

## 实施与复跑

在仓库根目录依次运行。阅读并同意 NVIDIA Omniverse EULA 后，可在当前 PowerShell 会话用 `$env:OMNI_KIT_ACCEPT_EULA = 'YES'` 跳过首次启动的交互提示。[NVIDIA Omniverse EULA](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)

```powershell
conda run -n torch python -m pip install -r scripts/attempt_01/requirements.txt
conda run -n torch python scripts/attempt_01/smoke_g1.py
conda run -n torch python scripts/attempt_01/build_apartment.py
conda run -n torch python scripts/attempt_01/render_move.py --build-only
conda run -n torch python scripts/attempt_01/render_move.py --reuse-scene --preview
conda run -n torch python scripts/attempt_01/encode_move.py --preview
conda run -n torch python scripts/attempt_01/render_move.py --reuse-scene
conda run -n torch python scripts/attempt_01/encode_move.py
conda run -n torch python scripts/attempt_01/encode_move.py --verify-only
```

打开 [furniture_move.usdc](../../usd/attempt_01/furniture_move.usdc)，选择 `/World/Cameras/Move`，从第 0 帧播放。场景通过相对路径读取 [apartment.usda](../../usd/attempt_01/apartment.usda) 和本地 G1 资产。保留这些文件的目录结构即可在另一台 Isaac Sim 6.2 主机上打开场景。脚本优先读取 `data/attempt_01/isaac_6_2` 中本次选用的 G1 资产，也接受 `--g1-usd` 指定官方 USD，或从 Isaac Sim 配置的资产根加载。[NVIDIA G1 资产说明](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_humanoid.html#g1)

包装可单独从 `/World/Cameras/Package` 俯视检查。加 `--package-only` 会生成仅含包装动作的预览 USD，并使用俯视相机输出。包装回放场景保存到 `usd/attempt_01/package_preview.usdc`。三秒主卧门样片对应全片第 861–932 帧，覆盖纸箱和 G1 先后穿过门洞的时刻。

相对初版，包装沿进门方向多直送 0.415 m，再沿走廊前移约半米。16.25–19.45 秒间完成第一次 90° 转向，29–32 秒间回正。终点为 `(2.70, -2.05)`，USD 绕 Z 轴为 `−90°`。转向沿用固定抓点和运动学步态，收近站位并缩短步幅。

全片 1,200 个姿态的碰撞检查包含 G1 的腿和脚，未发现墙体接触。箱体与 G1 的最小墙距分别为 3.0 cm 和 4.4 cm。回放 USD 的入户段在 10–23 秒间以 48 Hz 复查，最小净距分别为 3.75 cm 和 4.35 cm。用同一网格检查复核旧场景第 16 秒，检出了半高墙 `N15` 的腿脚相交。

## 交付验收

- 在本机 `torch` 环境用 Isaac Sim 6.2.0 和 RTX 5070 Ti 生成了 1280 × 720 的 G1、地面和灯光首帧。[G1 首帧](../../render/attempt_01/smoke_g1.png)
- 户型生成脚本复跑得到一致的 USDA，校验了 68 个墙体和门垛网格、0.8 m 墙高及两道门的 0.83 m 和 0.81 m 净宽。回放场景含 0–1199 帧、包装、G1、灯光和镜头。[户型 USD](../../usd/attempt_01/apartment.usda) · [搬运回放 USD](../../usd/attempt_01/furniture_move.usdc) · [包装单独回放 USD](../../usd/attempt_01/package_preview.usdc)
- 主卧门样片已核对 72 帧和 3 秒时长。画面中可看到纸箱先穿过门洞，G1 随后通过。[主卧门样片](../../render/attempt_01/bedroom_preview.mp4)
- 全片由 Replicator 输出 `render/attempt_01/frames/frame_00000.png` 至 `frame_01199.png`，经 FFmpeg 编码。FFprobe 实际读取了 1,200 帧，核对为 **1280 × 720、24 fps、50.000 秒**。成片验收覆盖抓放、入户后转向、两道门和退开后的落位画面。[50 秒成片](../../render/attempt_01/furniture_move.mp4)

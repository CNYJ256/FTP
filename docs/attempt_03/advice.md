我建议将 **Attempt 03 定义为 FTP 项目运动学阶段的完整验证实验，同时建立通往动力学仿真与机器人策略训练的标准接口。**

它不应该仅仅是把 Attempt 02 的14秒视频延长至完整搬运过程，而应该解决现有系统的通用性、几何约束完整性、运动数据标准化三个问题。

完成 Attempt 03 后，原则上不再需要大规模修改三维场景构建和运动学回放框架，后续开发重心可以逐渐转向机器人控制、物理仿真和 AI 训练。

# **一、Attempt 03 实验定位**

FTP 项目技术演进

Attempt 01

单机器人完整搬运

验证户型建模、逆运动学、基本搬运路线

Attempt 02

双机器人局部协同搬运

验证双机站位、入户及90°转向

Attempt 03

双机器人完整搬运与标准化

完整任务、联合碰撞、参数化、数据采集

下一阶段

Attempt 04

真实物理动力学仿真

接触力、重力、关节驱动、负载和平衡

Attempt 05

规模化训练数据生成

多户型、多家具、多任务

Attempt 06

机器人策略学习

利用学校算力进行模仿学习与策略优化

Attempt 07

自主协同家具搬运

闭环控制、环境适应与失败恢复

建议实验名称：

**Attempt 03 — 双人形机器人协同家具搬运全流程运动学验证与数据标准化**

*Full-Process Kinematic Validation and Data Standardization for Cooperative Furniture Transportation with Dual Humanoid Robots*

实验的核心研究问题是：

> 在给定户型、家具尺寸及机器人运动学约束的条件下，能否生成一条双人形机器人协同执行的完整搬运轨迹，并对全过程的空间可行性进行定量验证？

# **二、六个主要实验方向**

[Pro-HOI: Perceptive Root-guided Humanoid-Object Interaction | Chenjia Bai](https://images.openai.com/static-rsc-4/Azn3u9TUFF4o9Nux75YOadqIy_KIdv_bV9kHIjYO3Zs_Pqc01ayH4-JZfgOTd25dBjwWTS6Yd642n7MtgvJ_C3o3MwuxiQHJWJZ3IezUGZrlIRcup1qYdJzYzbD52Ad0QoQxmryGfHs1qxfjpzj36w7nPxgfsMtqMQBV4qRcnuk?purpose=inline)

**方向 A：双机器人全流程搬运**

将 Attempt 02 的入户转向扩展至整个住宅，包括狭窄走廊、主卧门、家具落位及机器人撤离。

优先级：P0 · 核心实验

[Autonomous Systems Lab | Autonomous Systems Lab at IIT Madras — research in mobile robotics, intelligent grasping, multi-agent systems, and autonomous driving.](https://images.openai.com/static-rsc-4/Z5txBo0vXFnBjiqFhPaxarWxjizKkilyaj2GgE3nMo1EaozEtHpnfjJ5ub9z0NqOFhtVR3xOxOG9bfczw8IJY0PbGwmVBCmKgZFhYWHM8PYSO45fQdwgiI4UB1gOrMNA_kbRuW6-RSsKAkI7lmEzQZbwpoZXPt1oFG6CFs9zpf0?purpose=inline)

**方向 B：联合路径规划**

将两台 G1 与家具作为一个具有可变构型的联合运动系统，而不是分别规划三个独立物体。

优先级：P0 · 核心算法

[Revit. Курс. Семейства Revit с нуля до PRO. Распродажа](https://images.openai.com/static-rsc-4/PrT9xppfm2q4EAj9UKt3acIlyG3RQTWzcGH3hIwE8tH0XdDbHP3RFdN2PxfJjdDEjF0d7WRAlrfldr2Y7F63PaQ9uj3gjWssZhuK0SuQMb3unm-DGtHQkUt5Ag1khlYOvagZE5PugglV647AmV5ZHkV87J49wH1p8-1cgXOK11Y?purpose=inline)

**方向 C：完整三维空间约束**

从0.8 m半高墙扩展到具有真实高度、门楣、门框和障碍物的三维碰撞环境。

优先级：P0 · 验证可信度

[Humanoid Demo: Experiments with Unitree G1](https://images.openai.com/static-rsc-4/IIRjfvhNtmTnGJgbPNEor3MpLLqCT69-m30FekGFRUveIfdIp-0_MlZngiEIGGNtOEK8cWrJ-P57Pwfi8omdJlqoKOpQiddixDKAOfCWZBJ5wKAyXJMKliWRcc3jkhkmrz1OkXqlDgR6BS-s0qt4qspWuuw3osXrkp0VgVL2SQw?purpose=inline)

**方向 D：动作连续性与运动学质量**

检查关节限位、手部跟踪误差、脚步连续性、身体姿态及双机协同同步性。

优先级：P0 · 控制基础

[Generative Design — How we are using it in architecture practice today | aec+tech](https://images.openai.com/static-rsc-4/mMvFJmZU6yle-S7uqlvK2RjkLiypnBvYNPvEhT7RbzfQ9praawZuPJY2h-qn3e6k3MbNpUxUA0uFzzKl7xjE4UoAi2nml5n3kFBfNZDsVz8HPOkNEH9Anu4zDyfDJ6zqzplEWSAL_M4SzCzqJhw5MTcxIuw6SpGxuXE3Lmv3_jE?purpose=inline)

**方向 E：实验参数化**

将户型、家具、机器人站位、抓取点和路线从硬编码转换成标准配置文件。

优先级：P1 · 后续扩展基础

[Releases LeRobot Studio: A Browser for Embodied Intelligence Data | IO-AI TECH](https://images.openai.com/static-rsc-4/1hccgtl2IC9hdDDeXJWjFnLNN8wenvYC5CAZpRL-lXzQzsl2zX3yuDkVkVdhgtW7lDdPXStiaMfDIDbpsGFxTJWkh0lbnJ0OwrA2uv-63XhbOMbWP7BB_lqbxRu_fuD8C9NP5dxfPMnDKbv6OyhA-TGJW8EJzeVVOzU-ShVkKrI?purpose=inline)

**方向 F：机器人运动数据采集**

输出可用于后续模仿学习、运动参考轨迹跟踪和路径决策训练的数据集。

优先级：P1 · AI训练基础

以上图片为技术方向参考，并非 FTP 项目实际实验截图。

# **三、方向 A：双机器人全流程搬运**

## **1. 实验基本条件**

尽量沿用 Attempt 01 和 Attempt 02 的实验条件，以保持实验之间的可比性。

| 参数       | 实验配置                    |
| -------- | ----------------------- |
| 机器人      | 2 × Unitree G1          |
| 搬运对象     | ercol 31252 沙发包装        |
| 包装尺寸（竖放） | 1.02 × 0.75 × 1.79 m    |
| 包装实际重量   | 58 kg                   |
| 搬运模式     | 前机牵引、后机推扶               |
| 初始抬升高度   | 0.075 m                 |
| 入户门净宽    | 0.83 m                  |
| 主卧门净宽    | 0.81 m                  |
| 起点       | 入户门外                    |
| 终点       | 主卧指定家具位置                |
| 仿真平台     | Isaac Sim 6.2.0         |
| 计算硬件     | RTX 5070 Ti Laptop 12GB |
| 控制方式     | 脚本运动学 + 双臂及双腿 IK        |

58 kg作为家具规格记录，本阶段不验证机器人实际承载58 kg的能力。

## **2. 完整搬运动作设计**

搬运过程概念示意，非实际 FTP 户型比例图。

1

**双机就位与抓取**

调整站位、下蹲、四手抓取、同步抬升

2

**入户与首次转向**

复用 Attempt 02 已验证轨迹

3

**走廊与客厅搬运**

协调步态、保持抓点、通过狭窄区域

4

**通过主卧门**

重新调整家具朝向，完成双机过门

5

**家具落位与撤离**

同步下降、释放抓点、两台机器人退开

建议将整个任务拆分成有限状态机 FSM，而不是继续依赖单个长时间轴控制所有动作。

```
APPROACH
    ↓
ALIGN
    ↓
CROUCH
    ↓
GRASP
    ↓
LIFT
    ↓
CARRY
    ↓
TURN
    ↓
PASS_DOOR
    ↓
ALIGN_TARGET
    ↓
LOWER
    ↓
RELEASE
    ↓
RETREAT
    ↓
COMPLETE
```

其中 `CARRY`、`TURN` 和 `PASS_DOOR` 可以根据路线多次循环执行。

### **对后续开发的影响**

未来接入真实动力学控制器时，可以保留任务状态机，只替换每个状态的执行函数。

例如现在的 `LIFT` 是直接计算家具高度与机器人姿态，未来则改为机器人关节驱动、接触抓取、力控制和抬升成功判定。

这样不需要重新设计整个搬运任务系统。

# **四、方向 B：联合路径规划**

这是 Attempt 03 最值得深入研究的算法部分。

目前 Attempt 01 的路线来自 JSON，而 Attempt 02 在 `dual_motion.py` 内部定义了硬编码的 `ROUTE`。

下一步应将家具轨迹和双机器人站位统一到一个联合规划框架。

## **1. 建立机器人—家具联合构型**

初期可采用固定前后站位的简化联合构型，后续再开放更多自由度。

定义联合规划状态：

\\[ q=(x,y,\theta,d_1,d_2,\phi_1,\phi_2) \\]

| 变量                  | 含义             |
| ------------------- | -------------- |
| \\(x,y\\)           | 家具中心位置         |
| \\(\theta\\)        | 家具旋转角度         |
| \\(d_1,d_2\\)       | 两台机器人相对家具的站位距离 |
| \\(\phi_1,\phi_2\\) | 两台机器人的相对朝向     |

本阶段可以先固定机器人站位参数，只搜索家具的 SE(2) 构型空间：

\\[ q=(x,y,\theta) \\]

然后根据家具位姿计算机器人站位、抓取点及脚步，并通过逆运动学验证。

## **2. 路径算法建议**

采用分层规划，而不是直接在所有机器人关节自由度中进行搜索。

**Layer 1：全局路线**

复用已有二维路线或 SE(2) A\* / Hybrid A\* 搜索

**Layer 2：联合构型检查**

验证家具和两台机器人的空间包络

**Layer 3：局部轨迹优化**

调整转角位置、站位距离、移动速度

**Layer 4：逆运动学验证**

检查实际手脚目标和关节限位

**Layer 5：三维碰撞验证**

逐姿态检查机器人、家具与环境

可以定义路径优化目标：

\\[ J=w_1L+w_2R+w_3C+w_4E+w_5T \\]

其中 \\(L\\) 为路径长度，\\(R\\) 为旋转代价，\\(C\\) 为低净空惩罚，\\(E\\) 为逆运动学跟踪误差，\\(T\\) 为执行时间。

碰撞、关节超限等情况应作为硬约束，而不仅是代价函数中的软惩罚。

### **对后续开发的影响**

这个规划器未来可以作为 Expert Planner（专家规划器），自动为机器人学习生成参考轨迹。

甚至后续可以训练神经网络学习规划器的决策，在保证安全约束的前提下减少搜索时间。

# **五、方向 C：真实三维空间约束**

目前 FTP 的碰撞检查基于0.8 m半高墙进行网格裁切投影。这是当前实验可信度的主要限制之一。

建议 Attempt 03 建立双层场景结构。

[남양주 진접2 B-1블록 공공분양](https://images.openai.com/static-rsc-4/g_sDhR-O0F_lG4p17B-GGBoq80KLTzB9TlViAq3IXNJHkHMsTqguVQOSxQhEzJMaqjLSmyEq0RCT-vPbpzev_pLgVydyXERnsCIMgo8bxWqEXRK7VYU4nCDg75v3Adj19ESjrznA_VFuxQOJzOWTD6oFzemU0wEIXe9L9tJCxPg?purpose=inline)

**Visual Layer**

可视化层

保持半高墙，方便观察机器人动作和家具路线。

[Building Developer](https://images.openai.com/static-rsc-4/PhKr37pXafLxkX450BntnJGGKc3j0brMKSbfkVGMH_xqeZEGRHe-L-LESy80QXNdtSq6sfg5EKaub8bfJImnnrRGe_r7GotNCRTk2L6rxA_THXA69vO4vi99FBm_tGpvl7aBiG8ts4_ebUsab3Q5bqpNNv6mp8klTPB2vIVjywg?purpose=inline)

**Collision Layer**

碰撞验证层

使用完整墙体高度、门楣及门框几何约束。

USD 场景结构可以设计为：

```
/World
├── Visual
│   ├── Walls
│   ├── Doors
│   └── Floor
├── Collision
│   ├── FullHeightWalls
│   ├── DoorFrames
│   ├── DoorLintels
│   └── Obstacles
├── Furniture
├── Robots
│   ├── G1_Lead
│   └── G1_Follow
├── Route
└── Cameras
```

需要注意，隐藏碰撞层的渲染可见性，并不意味着自动拥有正确的物理碰撞属性，两者必须独立配置。

## **门洞净空交互分析**

门洞净宽

78 cm

门洞净高

200 cm

家具通行宽度

75 cm

家具高度

179 cm

家具抬升高度

7.5 cm

单侧理论净距

# **1.5 cm**

顶部理论净距

# **13.5 cm**

箱体静态几何尺寸允许通过

门洞净高200 cm为演示假设，并非仓库已确认的实测值。计算假设箱体居中、竖直且正对门洞，不含机器人、提手、转向或动态误差。

对于现有沙发包装，如果主卧门净高为2 m，抬升7.5 cm之后，箱体顶部理论上还有13.5 cm空间；但左右两侧各只有3 cm空间。

这意味着后续如果引入真实动力学，机器人身体晃动、手部误差及箱体倾斜都可能影响通过能力。

因此需要明确区分：

| 碰撞类型        | Attempt 03    |
| ----------- | ------------- |
| 家具与墙体       | 必须检查          |
| 机器人与墙体      | 必须检查          |
| 家具与门楣       | 必须检查          |
| 两台机器人相互碰撞   | 必须检查          |
| 机器人与自身非相邻部件 | 应检查           |
| 机器人与家具非抓取部位 | 必须检查          |
| 手掌与抓取点      | 允许预期接触        |
| 脚掌与地面       | 允许预期接触        |
| 家具落位时与地面    | 允许预期接触        |
| 接触力及摩擦力     | 留给 Attempt 04 |

不能简单地将所有物体接触均判定为碰撞失败。

# **六、方向 D：运动学质量验证**

目前 `g1_pose.py` 已经具有基于 SciPy `least_squares` 的手臂和腿部逆运动学求解器，也会返回手部误差和脚部误差。

Attempt 03 不必重写整个 IK 系统，而是应该建立评价体系。


## **应该输出的实验图表**

家具及双机器人墙体净距随时间变化

家具

前机

后机

阈值

示例图表，仅用于说明预期报告形式，不是实验数据。

除此之外，建议输出关节角度曲线、关节速度曲线、四手抓点误差曲线、四脚运动轨迹、机器人间距曲线以及各阶段的执行时间统计。

这些信息比单纯输出一段成功搬运的视频更有科研价值。

# **七、方向 E：代码参数化与标准化**

这是 Attempt 03 对后续开发影响最大的工程任务。

建议避免将 Attempt 02 的代码完整复制到 Attempt 03，再不断叠加新的硬编码。保留历史实验，同时逐步抽取公共模块。

建议仓库结构：

```
FTP/
├── data/
│   ├── attempt_01/
│   ├── attempt_02/
│   └── attempt_03/
│       ├── experiment.json
│       ├── route.json
│       ├── grasp_config.json
│       └── robot_config.json
│
├── scripts/
│   ├── attempt_01/
│   ├── attempt_02/
│   └── attempt_03/
│       ├── run.py
│       ├── plan_route.py
│       ├── build_scene.py
│       ├── task_executor.py
│       ├── dual_motion.py
│       ├── validate.py
│       ├── export_dataset.py
│       └── render.py
│
├── core/
│   ├── scene/
│   ├── geometry/
│   ├── kinematics/
│   ├── planning/
│   └── dataset/
│
├── tests/
├── usd/attempt_03/
├── render/attempt_03/
├── results/attempt_03/
└── docs/attempt_03/
    ├── plan.md
    └── report.md
```

其中 `core/` 用于保存经过验证的公共代码，`attempt_03/` 负责本次实验特有的配置和执行逻辑。

## **统一实验配置文件**

例如 `experiment.json`：

```
{
  "experiment_id": "attempt_03",
  "simulation_mode": "kinematic",
  "floorplan": "data/attempt_01/floorplan.json",
  "furniture": "data/attempt_01/sofa.json",
  "route": "data/attempt_03/route.json",
  "robots": [
    {
      "id": "G1_Lead",
      "model": "unitree_g1",
      "role": "lead",
      "locomotion": "backward"
    },
    {
      "id": "G1_Follow",
      "model": "unitree_g1",
      "role": "follow",
      "locomotion": "forward"
    }
  ],
  "transport": {
    "mode": "dual_bimanual",
    "lift_height_m": 0.075,
    "start": "entrance",
    "goal": "master_bedroom"
  },
  "collision": {
    "visual_wall_height_m": 0.8,
    "physical_wall_height_m": null,
    "door_height_m": null,
    "minimum_clearance_m": 0.02
  },
  "sampling": {
    "validation_hz": 120,
    "dataset_hz": 60,
    "render_fps": 24
  }
}
```

墙高、门高暂时设为 `null`，需要从实际尺寸或明确的实验假设中获取，不建议静默填入一个未经确认的数值。

### **对后续 GPT 集成的影响**

以后 GPT 不必为每个新户型重新编写所有 Python 脚本，只需要生成符合 Schema 的实验配置。

**GPT**

读取户型图、家具规格及搬运需求

**标准化 JSON**

Floorplan / Furniture / Route / Task

**FTP 通用执行引擎**

数据校验、场景生成、规划、运动控制

**Isaac Sim**

自动执行实验及生成结果

**结构化实验反馈**

成功 / 失败原因 / 碰撞位置 / 建议调整

反馈至 GPT 或路径规划器

这将是 FTP 从单一实验仓库发展为通用家具搬运仿真系统的关键一步。

# **八、方向 F：为后续 AI 训练采集数据**

这一阶段暂时不训练神经网络，但需要建立未来训练所需要的数据协议。

建议使用 HDF5 记录完整的 Episode。

```
episode_000001.h5
├── metadata
│   ├── floorplan_id
│   ├── furniture_id
│   ├── simulation_mode
│   ├── robot_model
│   └── success
│
├── observations
│   ├── timestamp
│   ├── lead_root_pose
│   ├── follow_root_pose
│   ├── lead_joint_positions
│   ├── follow_joint_positions
│   ├── joint_velocities
│   ├── furniture_pose
│   ├── furniture_dimensions
│   ├── target_pose
│   └── wall_clearances
│
├── reference_actions
│   ├── lead_joint_targets
│   ├── follow_joint_targets
│   ├── grasp_targets
│   ├── foot_targets
│   └── task_phase
│
└── validation
    ├── collision_flags
    ├── hand_tracking_errors
    ├── foot_tracking_errors
    └── joint_limit_violations
```

必须区分 `reference_actions`（运动参考指令）与真正通过动力学控制器执行的 `actions`。当前的关节速度也是由运动学轨迹计算得到，并非真实物理仿真反馈。

## **数据可以用于什么训练？**

| 未来训练方向     | Attempt 03 数据价值 |
| ---------- | --------------- |
| 家具搬运路径预测   | 高               |
| 双机器人协同站位预测 | 高               |
| 抓取姿态预测     | 高               |
| 搬运任务阶段分类   | 高               |
| 机器人参考运动生成  | 高               |
| 逆运动学近似模型   | 高               |
| 碰撞风险预测     | 高               |
| 真实关节力矩控制   | 不足              |
| 负载平衡控制     | 不足              |
| 抓取力控制      | 不足              |

后面三项需要 Attempt 04 及之后的真实动力学数据。

这样可以避免未来拿到学校的 K100-AI 或910B4算力之后，却没有适合训练的数据。

# **九、实验对照组设计**

为了让 Attempt 03 具有更强的科研属性，建议不要只做一次成功演示，而是建立对照组。

| 实验编号 | 实验内容         | 研究目的         |
| ---- | ------------ | ------------ |
| 03-A | 单机器人原始路线     | 建立历史基线       |
| 03-B | 双机器人直接复用单机路线 | 分析联合构型造成的约束  |
| 03-C | 双机器人优化路线     | 验证协同规划效果     |
| 03-D | 半高墙与完整墙体对照   | 分析三维约束的影响    |
| 03-E | 不同抬升高度       | 分析垂直净空影响     |
| 03-F | 不同家具尺寸       | 验证参数化能力      |
| 03-G | 不同门宽         | 分析临界通行条件     |
| 03-H | 不同机器人站位距离    | 分析协同构型对路径的影响 |

例如可以进行以下参数扫描：

### **参数扫描实验规模估算**

门宽配置数量

5

抬升高度配置数量

4

机器人站位配置数量

3

单组实验计算耗时（假设）

120 秒

全组合实验数

# **60 组**

串行计算时间

# **2.0 h**

仅为实验规模计算器，单组耗时为可调假设，未计入渲染及失败重试。

不需要为每组实验都渲染 MP4。大部分实验只需要无界面运行、碰撞检测和数据输出，选取具有代表性的结果渲染即可。

这对12GB显存的本地电脑尤其有利。

# **十、具体开发步骤**

03.1

**建立 Attempt 03 基线**

保留实验一和实验二，复用现有户型、G1资产及IK代码，建立独立实验配置。

交付物：experiment.json、plan.md

相对工作量

03.2

**升级环境碰撞模型**

分离可视墙与完整碰撞墙，增加门楣、门框和全身碰撞约束。

交付物：apartment_collision.usda

相对工作量

03.3

**完成双机联合路径**

复用已验证的入户轨迹，以单机完整路线为初始参考，重新验证双机转向与主卧通行空间。

交付物：route.json、路径检查结果

相对工作量

03.4

**完整动作状态机**

实现接近、抓取、抬升、双机协同搬运、落位、释放与撤离。

交付物：task_executor.py、dual_motion.py

相对工作量

03.5

**全过程运动学验证**

验证手脚误差、关节角度、速度、非预期接触和双机之间的碰撞。

交付物：validation.json、metrics.csv

相对工作量

03.6

**参数化与公共模块抽取**

将硬编码路线、站位和抓点移入配置文件，建立可重用执行接口。

交付物：core/、JSON Schema、单元测试

相对工作量

03.7

**数据集导出**

保存时间序列、机器人状态、参考动作、验证指标与失败标签。

交付物：episode_000001.h5

相对工作量

03.8

**运行对照实验**

开展路线、门宽、抬升高度及站位变化实验，记录成功和失败条件。

交付物：benchmark.csv、实验图表

相对工作量

03.9

**渲染与实验归档**

生成完整视频、关键帧、USD场景、实验结论和复跑命令。

交付物：dual_full_move.mp4、report.md

相对工作量

# **十一、Attempt 03 对后续开发的影响**

| 后续阶段              | Attempt 03 提供的基础      |
| ----------------- | --------------------- |
| Attempt 04 动力学仿真  | 完整任务状态机、参考关节轨迹、场景碰撞体  |
| Attempt 05 数据集生成  | 标准配置、自动执行接口、HDF5 数据协议 |
| Attempt 06 AI训练   | 专家规划器、运动学参考数据及失败样本    |
| Attempt 07 双机自主搬运 | 联合规划框架、状态定义与协同任务接口    |
| GPT 自动搬运系统        | JSON 输入规范、执行引擎及结构化反馈  |
| 科研论文              | 可复现实验、基线、对照组及量化指标     |
| 真实机器人部署研究         | 空间可行性参考，但仍需物理控制验证     |

最重要的设计原则是让规划器与控制器解耦。

**统一任务与路径规划器**

Attempt 03 建立，后续持续复用

**Kinematic Backend**

Attempt 03IK + 预设运动轨迹

**Dynamic Backend**

Attempt 04PhysX + 全身控制器

**专家参考轨迹**

运动规划与数据生成

**物理执行数据**

接触力与真实控制反馈

**机器人策略训练**

Attempt 05–06 · 本地仿真 + 学校算力

未来即使更换机器人型号、物理引擎或者 AI 控制策略，原有的户型解析、三维场景生成、任务规划和数据管理模块仍然具有复用价值。

# **十二、最终验收清单**

## **Attempt 03 开发清单**

保留 Attempt 01 和 Attempt 02 的历史实验及复跑能力

实现完整高度墙体及门楣碰撞验证

实现双机器人联合构型路径规划

完成双机从入户门外至主卧的完整搬运

完成家具下降、释放及双机撤离

验证墙体、家具及机器人之间的非预期碰撞

输出手脚跟踪误差及关节运动指标

将路线和实验参数移入 JSON

建立基本数据校验及自动化测试

导出完整 HDF5 运动学参考数据

完成参数变化与对照实验

生成完整 USD 场景

生成完整搬运 MP4 视频

编写实验计划、实验报告及复跑说明


# **十三、Attempt 03 的范围控制**

本次实验不建议引入以下内容：PPO 强化学习、GR00T 大模型训练、VLA 微调、真实抓取力控制、双机器人动力学负载分配、ROS 2 实机部署。

这些任务会显著扩大实验范围，并且当前尚未建立相应的物理控制与训练基础。

建议将完整基准场景作为必须完成的 P0 目标，通用规划搜索、跨户型测试和批量数据集生成作为逐步扩展的目标。如果完整双机路线在真实尺寸约束下不可行，应记录失败原因，而不是通过修改真实家具尺寸或取消碰撞约束强行完成演示。

本方案基于目前 FTP 仓库的 Attempt 01、Attempt 02 代码及报告设计，具体门楣高度、完整双机路线可行性和 IK 精度仍需实验验证。本次没有修改仓库。

**Attempt 01 解决了单机器人能否沿规划路线完成运动学搬运；Attempt 02 解决了双机器人能否协同通过复杂入户转角；Attempt 03 应当解决如何将双机器人搬运变成一个可参数化、可复现、可验证、可生成训练数据的完整系统。**

这样，Attempt 04 才能集中解决真正困难的机器人动力学与全身控制问题，而不是继续消耗精力在场景建模和重复编写搬运动画脚本上。****
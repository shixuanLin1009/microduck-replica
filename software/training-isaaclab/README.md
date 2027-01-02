# 飞特 HD-1910 复刻版：Isaac Lab 训练任务

在 Isaac Lab 官方的 MicroDuck 任务（`IsaacContrib-Velocity-*-MicroDuck`）上，只把机器人换成
飞特版：HD-1910 舵机的 BAM 模型、2S 电池压降、飞特整机质量。奖励、61 维观测、指令、地形
完全沿用官方任务，所以策略接口与 mjlab 版（[../training](../training)）一致。

为什么有这一版：Isaac Lab 支持相机传感器（Newton Warp 渲染器，装了 Isaac Sim 还可用 RTX），
以后要做带视觉的策略时可以直接在这里加相机。mjlab 版继续保留，用于对照和 CPU sim2sim。

| 任务 | 说明 |
|---|---|
| `Replica-Velocity-Flat-MicroDuck-HD1910` | 平地行走，4096 环境 |
| `Replica-Velocity-Rough-MicroDuck-HD1910` | 崎岖地形，16384 环境，默认左右对称数据增强 |
| `Replica-Velocity-Flat-MicroDuck-HD1910FT` | 平地行走，舵机改用**飞特官方** HD-1910 m6 参数，默认左右对称数据增强 |

都可加 `presets=backlash` 使用带 ±1° 齿隙铰链的机器人模型。

平地 `HD1910` 任务默认**不开**左右对称；2026-12-02 实测不开时策略学成左右不对称的步态（两髋 yaw
同向、靠甩头平衡），训练时请加 `--agent rsl_rl_with_symmetry_cfg_entry_point`。`HD1910FT`
任务默认就开。

### 飞特官方参数版（`HD1910FT`）

只换舵机参数，其余（`kp_fw=5`、供电、质量、延迟、奖励、观测）与 `HD1910` 相同，
`tests/test_isaaclab_cfg.py` 会检查这一点。参数文件见 [params/](params/README.md)
（飞特 ftservo-bam `79eff6d` 的 m6，原样保存）。飞特的 `HD1910Actuator` 是标准 BAM
电压控制：占空比 = 误差 × kp × 0.163，限幅 ±0.97，无限流、无目标限速，直接对应
Isaac Lab BAM 驱动的 `error_gain=0.163`。

| P=5、7.4 V | 陆吾 1910 M6（`HD1910`） | 飞特 m6（`HD1910FT`） |
|---|---|---|
| 堵转力矩 | 0.91 N·m | 1.37 N·m |
| 小误差静刚度 | 1.03 N·m/rad | 1.15 N·m/rad |
| 空载转速 | 11.5 rad/s | 12.7 rad/s |

两份哪份更接近真机**还没在台架上验证**。2026-12-02 两版各平地对称训练 6000 轮，步态几乎一样
（膝盖平均弯约 ±0.78 rad，比官方 XL330 同样 6000 轮的 ±0.40 蹲得深），飞特版膝盖扭矩饱和时间
较少（27% 对 37%）。以上都只是仿真结果。

## 技能任务（爬起、踢球、跳跃、空翻、跳舞）

全部使用飞特官方 m6 参数、820 g 整机质量，接口与行走相同（61 维观测、14 维动作、50 Hz），
平地，物理引擎 MuJoCo Warp（Newton 后端）。

| 任务 | 内容 | 轮数 | 来源 |
|---|---|---|---|
| `Replica-StandUp-Flat-MicroDuck-HD1910FT` | 趴、仰、坐姿爬起 | 6000 | Isaac Lab `exp/microduck` |
| `Replica-KickRight-…` / `Replica-KickLeft-…` | 右脚、左脚踢球（左脚为右脚任务的镜像） | 3000 | Isaac Lab `exp/microduck` |
| `Replica-Hop-…` | 收到指令后原地跳一次并站稳 | 5000 | 本仓库 `software/training` |
| `Replica-Backflip-…` / `Replica-FrontFlip-…` | 踏板抛起后完成后空翻、前空翻并落地 | 6000 | microduck_rl `feat/backflip`，经 `software/training` |
| `Replica-BackTumble-…` / `Replica-FrontTumble-…` | 从站姿靠自己的马达向后、向前翻一圈再站稳，中途可以用头或背撑地 | 4000 | 思路来自 microduck_rl 的 roulade |
| `Replica-Dance-…` | 跟随一段 18 秒的舞蹈 | 7000 | `software/training` |

`Backflip` / `FrontFlip` 由一块按预定轨迹运动的踏板把机器人抛起，代替人手；**不是**机器人自己
从地面起跳，只留作参考。不用踏板的版本是 `BackTumble` / `FrontTumble`：收到 0.5 s 的指令后翻一圈，没有指令时站着；一部分机器人从翻到
一半的姿势开始，翻转不论着地或腾空都计分，腾空的部分另外加分。
张嘴不需要训练，嘴的舵机不在 14 维动作里。

```bash
# 依次训练、评分、导出 ONNX、录影；结果写到 logs/skills/<技能>.{json,onnx,mp4,log}
bash scripts/train_skills.sh                      # 除踏板空翻外的全部技能
bash scripts/train_skills.sh hop backflip:3000    # 指定技能，可指定轮数
ENVS=64 bash scripts/train_skills.sh hop:5        # 冒烟测试

# 单独评分（在 Isaac Lab 目录执行）
uv run --no-sync python /path/to/scripts/skill_eval.py hop model_4999.pt --json hop.json
```

新增一个技能需要三处：`skills/` 里的环境配置、`tasks.py` 里的一行注册、`skill_tests.py` 里 `SKILLS`
的一个条目（名称、时长、怎样算成功）。训练脚本、评分脚本和网页控制台都从这里读取，不用另外修改。

脚本把本目录的 `src` 放在 `PYTHONPATH` 最前面，因此可以从 git worktree 直接训练，不影响
已安装的版本。Isaac Lab 默认在 `~/IsaacLab-3.1`，可用 `ISAACLAB=` 修改。

`src/microduck_hd1910_isaaclab/skills/pollen/` 是从 Isaac Lab `exp/microduck` 分支原样取来的
爬起和踢球任务（BSD-3-Clause），说明见该目录的 README。

验证状态（2026-12-26 12:15，**仅仿真**，RTX 5090，4096 环境训练，512 环境评分，未在实机上验证）：

| 技能 | 结果 | 尚存问题 |
|---|---|---|
| 跳跃 | 100% 跳起并站稳，滞空 0.16 s，约 3.1 cm | 落地深蹲约 0.5 s |
| 后空翻（踏板） | 99.6% 转满一圈并站稳 | 落地后头仰约 2 s |
| 前空翻（踏板） | 99.0% 转满一圈并站稳 | 落地后头部持续上下摆动 |
| 右脚 / 左脚踢球 | 100% 踢中，不摔倒，球速约 1.3 m/s | |
| 后翻 / 前翻（不用踏板） | 100% 转满一圈并站稳，只翻一次，侧倾中位数 14° / 18° | 头顶撑地；站起后朝向偏约 50° |
| 跳舞 | 98.4% 跟上舞步并站稳，左右倾 / 俯仰误差 6.8° / 1.2° | 左右倾最不准 |
| 爬起 | 趴、仰、侧躺、坐姿都 100%，中位数 0.3–0.5 s | 坐姿会先往前趴下再站起 |

空翻的踏板抛起速度高于上游（后空翻 2.6–3.0 m/s），落地较重，只用于仿真。

## 与官方 XL330 任务的差别

| 项目 | 官方 | 本版本 |
|---|---|---|
| 舵机模型 | XL330 m6，`kp_fw=200`，限流 1.75 A | HD-1910 m6（LuwuDynamics `1910_m6.json`），`kp_fw=5`，无限流，PWM 上限 0.97 |
| 供电 | 6.5–8.2 V，压降增益 0–0.2，下限 6.0 V | 6.4–8.4 V，压降增益 0–0.4，下限 5.0 V |
| 质量 | 原模型（约 737 g），仅躯干 ±5% | 所有刚体缩放到 820 g（按 USD 实际总质量计算比例），每个刚体再 ±10% |
| 命令延迟 | 3–6 个仿真步 | 相同 |

HD-1910 在 BAM 中是 `sts3215` 类型：占空比 = 误差 × kp × 0.166 × `error_gain_ratio`。
Isaac Lab 的 BAM 驱动只有一个 `error_gain`，因此取 `0.166 × 1.3217 = 0.2194`。参数文件里的
目标限速 `max_velocity=100 rad/s` 每步可走 0.5 rad，等于不限速，这里不建模。
`tests/test_constants.py` 检查所有数值与 mjlab 版和参数文件一致。

验证状态（2026-12-01）：在 RTX 5090（Linux 驱动 580.178.04，Isaac Lab `ed56359`）上，Flat 和
Rough 两个任务各跑了 64 环境 × 5 轮冒烟训练，均正常结束（物理后端 `newton_mjwarp`，日志显示质量
0.7372 kg → 0.8200 kg，×1.1123）；`tests/` 5 项通过。**尚未跑过正式训练，也未在实机上验证策略。**

## 安装（在有 NVIDIA GPU 的 Linux 电脑上）

要求（Isaac Lab 3.1）：Ubuntu 22.04+，Turing 或更新的 GPU。驱动 580.178.04 已实测可用
（`nvidia-smi` 查看），更低版本未测。只装 Newton 后端，不需要 Isaac Sim。

Isaac Lab 3.1 的 `isaaclab train` 没有 `--headless` 参数，默认就不开窗口。

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout ed56359          # 本任务验证时的版本（2026-12-01 main，3.1.0）
uv sync
uv pip install -e /path/to/microduck-replica/software/training-isaaclab
uv run --no-sync isaaclab list_envs | grep HD1910
```

之后的命令都在 IsaacLab 目录执行，用 `uv run --no-sync`，避免 uv 把这个包同步掉。

## 训练

```bash
# 冒烟测试
uv run --no-sync isaaclab train --task Replica-Velocity-Flat-MicroDuck-HD1910 \
    --rl_library rsl_rl --num_envs 64 --max_iterations 5

# 平地正式训练（称重后改质量）
MICRODUCK_HD1910_MASS_KG=0.820 uv run --no-sync isaaclab train \
    --task Replica-Velocity-Flat-MicroDuck-HD1910 --rl_library rsl_rl --max_iterations 6000

# 看结果并导出 ONNX（写到 logs/.../exported/policy.onnx）
uv run --no-sync isaaclab play --task Replica-Velocity-Flat-MicroDuck-HD1910 \
    --rl_library rsl_rl --checkpoint latest --viz newton
```

质量也可以不用环境变量，直接用 Hydra 覆盖：
`env.events.mass_inertia.params.target_mass_kg=0.835`。

官方配方默认 50000 轮；6000 轮是 mjlab 版的经验预算，按曲线再调整。导出的 ONNX 输入 61 维、
输出 14 维，可以用 mjlab 版的 `scripts/infer_policy.py --hd1910` 做 CPU sim2sim 对照。

## 训练速度

`src/microduck_hd1910_isaaclab/inverse_weights.py` 替换了 MuJoCo Warp 的 `set_const_0`，所有任务自动使用。
域随机化会改质心和电机惯量，4096 个环境时几乎每一步都有机器人重置，MuJoCo Warp 3.17 就要用三百多次
GPU 调用逐个求解逆惯量。这里改成一次求出整个逆矩阵，其余步骤录成计算图重放。只在 `set_const_0` 的源码与
3.17 相同时替换；MuJoCo Warp 更新后会打印一行警告并改用原版，这时要重新检查。

2027-01-02 在 RTX 5090 上实测（`HD1910FT` 平地，对称训练，4096 环境，每版 6 个随机种子各 500 轮）：

| | 原版 | 现在 |
|---|---|---|
| 每秒步数 | 22.0 万 | 27.8 万（+26.5%） |
| 500 轮训练时间 | 226.5 s | 180.0 s |
| 最后 50 轮平均奖励 | 132.1 ± 2.3 | 131.1 ± 2.9 |

数值与原版的差别不超过原版在 GPU 上两次计算之间的差别。6 个种子没有测出奖励差别，但不能排除约 3% 以内的
差别；完整长度的训练和真机没有测过。

4096 个环境时 GPU 利用率只有约 67%，时间主要花在与环境数无关的逐次 GPU 调用上。环境数 8192 时每秒步数是
4096 的 1.5 倍，16384 时是 1.84 倍（接近 400 W 功耗上限；各测一次，用的是录成计算图之前的版本）。
环境数会改变学习过程，同样时间内能否学得更好还没测。放宽求解器容差到 1e-5、`torch_compile_mode=default`
都没有可测的收益，所以没有采用。

`scripts/profile_training.py` 量出时间花在哪里，用法见文件开头。

## 测试

```bash
python -m pytest software/training-isaaclab/tests/test_constants.py   # 不需要 Isaac Lab
# 在 Isaac Lab 目录执行。Isaac Lab 环境不带 pytest，用 --with 临时加入
uv run --no-sync --with pytest python -m pytest /path/to/software/training-isaaclab/tests
```

如果装了 ROS（`PYTHONPATH` 指向 `/opt/ros/...`），pytest 会自动加载 ROS 的插件并报
`No module named 'lark'`。在命令前加 `env -u PYTHONPATH` 即可。

## 来源

- 任务、MDP、机器人 USD：[isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab)
  `isaaclab_tasks/contrib/microduck`、`isaaclab_assets/robots/microduck.py`（BSD-3-Clause）
- HD-1910 BAM 参数：[LuwuDynamics/xgoduck_rl](https://github.com/LuwuDynamics/xgoduck_rl)（Apache-2.0），
  见 [参数来源](../training/src/mjlab_microduck/robot/hd1910/README.md)
- 本目录代码：Apache-2.0

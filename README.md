# Revo TMA · 固定基座圆旋钮开门

仿真平台为 RML63II-6FB 六轴臂和 BrainCo Revo2 触觉版右手。采用 mjlab 的 Simulation、MuJoCo Warp 的批量刚体与接触求解、PyTorch 的 PPO 和在线潜变量回归。只依靠策略产生 12 维位置增量。没有真机接口、视觉、执行期 IK、轨迹、抓取约束或手工切换动作。

依据 [TMA v1 正文，特别是 III–V 节、图 2–5 和表 I](https://arxiv.org/html/2611.18976v1)、[9 页 PDF](https://arxiv.org/pdf/2611.18976v1) 与[项目页](https://humanoid-tma.github.io/)。v1 末尾为参考文献，未见另附的算法附录。这里复现的是公开算法与协议，短训权重仅用于检查流程。

## 运行

本机已创建 `revo_tma`。换机时用 `conda create -n revo_tma python=3.11 pip -y`，激活后执行 `python -m pip install -r requirements.txt`。需要 CUDA。首次使用会为本机编译 Warp 内核，可能数分钟没有进度输出。mjlab 依赖的 TorchScript 弃用提示和轴杆圆柱的 MULTICCD 提示是已知项，圆柱与网格或盒子每对至多一个接触点，旋钮外缘为独立椭球。

```bash
cd /home/mr-beaver/Documents/robot/revo_tma
conda activate revo_tma
python check.py

# 固定物理参数，短跑无噪声 PPO
python train.py oracle --fixed --updates 100 --out runs/quick
python eval.py runs/quick/last.pt --oracle --fixed --clean --episodes 32

# 完整随机化。先干净观测，自动切换带噪声微调，再在线训练学生
python train.py oracle --method tconv --out runs/main
python train.py adapt --from runs/main/last.pt --out runs/student
python eval.py runs/student/deploy.pt --episodes 4096 --seed 1000
python eval.py runs/student/deploy.pt --render
python eval.py runs/student/deploy.pt --record runs/replay.mp4

# 中断后分别使用对应命令。省略 --updates/--steps 会跑到该阶段默认总预算
python train.py oracle --resume runs/main/last.pt
python train.py adapt --resume runs/student/last.pt
```

短跑两阶段可设 `--updates 30 --clean-updates 3` 再对 adapt 设 `--updates 12`。训练时 `--steps` 和 `--updates` 指本次新增预算，前者按完整 rollout 向上取整。每次更新最多 32 个主动控制步，回合末截短。新训练默认输出到 `runs/方法_dr或fixed_种子/阶段/`，已存在日志时请换 `--out` 或续训。训练检查点带配置、优化器、进度、随机数状态、当前物理状态、滤波器、指标和历史。恢复使用原并行数与配置，GPU 接触规约次序可能导致数值差异。切换观测噪声时重新采样回合，避免混用干净与带噪历史。

每次保存原子替换 `last.pt`，预训练结束另存 `clean.pt`。二阶段和 Reactive 同时生成 `deploy.pt`，仅含运行配置、计数和部署网络。评估默认使用随机物理、带噪观测、确定性均值动作。显式加 `--oracle` 才能用特权教师诊断。回放默认一个回合，录制首个世界。无桌面用 `--record`，默认 EGL。可加 `--csv 路径` 指定评估输出。

## 完整开门的物理可行性

[verify_feasibility.py](verify_feasibility.py) 在原始 `Door(fixed=True, noisy=False)` 里验证一条确定性的控制轨迹。激活 `revo_tma` 后运行以下命令，省略 `--record` 可跳过首回合录像。每次复测可用 `--out` 指定新目录。

```bash
python verify_feasibility.py --repeats 3 --record --out runs/feasibility_recheck
```

脚本利用固定场景几何在独立的 MuJoCo 数据中求解手腕 IK 和四指初次接触角。它把旋转与推门沿弧线运动的目标转换成 12 维位置增量，在原环境中从重置开始只调用 `Door.step()` 控制机器人。保留 3 秒静置、50 Hz 控制、500 Hz 物理、原始耦合、限速、限矩、摩擦和碰撞。没有对运行中的门、手或锁舌写入状态、绑定物体或施加外力。训练和策略评估都不调用这个脚本。

验收要求转腕前在闭锁状态下连续完整抓取 50 步，随后在门角小于 1° 时将旋钮转至至少 35°，并实际回缩锁舌至少 12 mm。此后到门角达到 20° 期间必须持续完整抓取、保持解锁，达到目标时旋钮仍需至少 35°。还需通过原环境的 `grasp`、`open` 和整回合安全检查。任一复测失败时脚本返回非零退出码。

本机三次固定重置全部通过。每次都在 8.40 秒抓稳满 1 秒，9.88 秒解锁，10.08 秒旋钮达到 35°，10.98 秒门角超过 20°。此时三次旋钮角为 36.30°–36.44°，锁舌回缩 14.52–14.58 mm。门打开后，旋钮在弹簧作用下逐渐回位。完整抓取连续 630 步，持续到 20 秒回合结束，最终门角为 21.62°–21.79°。

三次复测采用同一初始条件和同一轨迹，只能证明当前固定仿真模型存在可执行解。拇指屈伸驱动在 609–620 个控制采样点达到 1.1 N·m 限矩，旋钮软接触的最大几何重叠约 3.60 mm。接触重叠来自仿真求解器，不能当作实测指腹形变。真机、随机化覆盖率和 PPO 能否学到这条轨迹仍需分别验证。

[汇总](runs/feasibility/summary.json) · [回放](runs/feasibility/rollout.mp4) · [首回合曲线](runs/feasibility/trajectory.png) · [首回合逐步数据](runs/feasibility/trace_1.csv)。各 `trace_*.csv` 以 50 Hz 记录实测角度、锁舌行程、感测区接触、未滤波接触合力模长、动作、位置目标、力矩和完整关节状态。时间从重置开始。图为本次结果快照。

## fixed_v2 固定环境对照

新训练默认采用 [config.yaml](config.yaml) 中的 fixed_v2 系数。保留 [fixed_v1](runs/fixed_v1/) 的原始日志和权重。评估、续训和从教师训练学生均读取检查点里的配置，因此 fixed_v2 从头训练，单独输出到 `runs/fixed_v2/`。

| 奖励系数 | fixed_v1 | fixed_v2 |
|---|---:|---:|
| `reach` | 0.20 | 0.05 |
| `action` | 0.0005 | 0.000125 |
| `change` | 0.001 | 0.00025 |

三项同时缩小到 1/4，保留接近与动作惩罚的相对比例，使有效旋转和开门进度相对权重提高到原来的 4 倍。抓取门控为零时，没有新增的抓取信号。四指仍按感测中心 12 mm 半径判定。奖励结构、`length=0.06`、`eta=0.25`、`knob=60`、`hinge=100`、角度上限和 PPO 设置不变。

以下命令在项目目录、已激活 `revo_tma` 环境时运行。使用与 fixed_v1 相同的 1024 个固定世界、干净观测和训练种子 42。1300 次更新约 4190 万主动样本，按 fixed_v1 吞吐量估算约 50 分钟，实际用时受接触密度和 GPU 负载影响。

```bash
python train.py oracle --method tconv --fixed --envs 1024 --seed 42 --updates 1300 \
  --keep-updates 270 540 810 1300 --out runs/fixed_v2

# 每个检查点单独保存评估 CSV，避免同名结果被覆盖
for u in 270 540 810 1300; do
  python eval.py "runs/fixed_v2/update_${u}.pt" --oracle --fixed --clean \
    --episodes 128 --seed 1000 --csv "runs/fixed_v2/eval_${u}.csv"
done

# 可选，按相同条件复测旧权重，结果写到新目录
python eval.py runs/fixed_v1/last.pt --oracle --fixed --clean --episodes 128 --seed 1000 \
  --csv runs/fixed_v2/eval_fixed_v1.csv
python eval.py runs/fixed_v2/last.pt --oracle --fixed --clean --render --csv runs/fixed_v2/replay.csv
```

`--keep-updates` 指定绝对更新编号，额外保留可恢复的 `update_编号.pt`。常规保存仍覆盖 `last.pt`。中断后以 **last.pt 内的更新编号** 计算剩余预算。例如已保存到第 810 次，可运行 `python train.py oracle --resume runs/fixed_v2/last.pt --updates 490`。续训继承保留列表，再次指定可替换列表。

### 训练与评估指标

`train.csv` 在完整回合结束时记录各环境的回合指标均值，其余行的回合字段留空。评估 CSV 每回合一行。训练动作含探索噪声，评估使用确定性动作。比较版本时优先看 `grasp`、`open`、`unlock_rate`、`failed` 以及角度分布，原始回报受权重变化影响。

| 字段 | 含义 |
|---|---|
| `return` / `active_return` | 整回合回报 / 仅主动控制阶段的回报。前者包含 3 秒静置，后者与以下分项均排除静置及安全终止当步和之后的停放步。 |
| `r_reach`、`r_knob`、`r_hinge` | 加权接近、旋钮、开门奖励累计值。后两项已乘抓取门控，开门还要求当前旋钮达到解锁角。 |
| `pen_action`、`pen_change` | 加权动作和动作差分惩罚的正值累计量。 |
| `pinch_rate`、`full_rate` | 有效主动步中拇指加恰好一指、拇指加至少两指的比例。无有效步时记 0。 |
| `unlock_rate` | 有效主动步中旋钮曾达到 30° 的回合比例。逐回合为 0 或 1，不要求抓取门控，也不代表开门成功。 |
| `action_std` | 仅训练日志，每个日志点记录当前 12 维探索分布标准差的均值。 |

分项可按 `active_return ≈ r_reach + r_knob + r_hinge - pen_action - pen_change` 核对。`reward` 仍为日志区间内各 rollout 的平均步奖励再取均值。续写旧版 CSV 时保留原列，新诊断需用 `--out` 指定新目录。由旧检查点恢复的首个不完整回合缺少前段分项，新诊断留空，下一回合起正常记录。

## 对照实验

| 方法 | 参数 | 每帧触觉 | 普通观测维度 | 训练 |
|---|---|---|---:|---|
| TMA-TConv | tconv | 四指各 4 维锥坐标 | 47 | 两阶段 |
| TMA-GRU | gru | 同上 | 47 | 同一教师，换 GRU |
| Binary Contact | binary | 感测区内接触位 | 35 | 两阶段 |
| Normal Load | normal | 非负法向力 | 35 | 两阶段 |
| Shear Components | shear | 两个有符号切向分量 | 39 | 两阶段 |
| RMA | rma | 无触觉，保留本体、位置目标和几何 | 31 | 两阶段 |
| Reactive Policy | reactive | 二值接触 | 35 | 三帧直接 PPO，无潜变量 |

按[论文 V-B、V-C](https://arxiv.org/html/2611.18976v1#S5)区分二值消融和 Reactive。后两种基准原用于真机比较，此处统一放至仿真。所有方法共用物理、初始分布、奖励、动作、截断、训练超参数与评估标准。信号消融同时替换 Actor 和学生的触觉，分别重训教师，绝不把全触觉教师的输入简单清零。以下复用之前训练的主教师。

```bash
python train.py adapt --method gru --from runs/main/last.pt --out runs/gru
python eval.py runs/gru/deploy.pt --episodes 4096
for m in binary normal shear rma; do
  python train.py oracle --method "$m" --out "runs/$m/oracle" &&
  python train.py adapt --from "runs/$m/oracle/last.pt" --out "runs/$m/student" &&
  python eval.py "runs/$m/student/deploy.pt" --episodes 4096
done
python train.py oracle --method reactive --out runs/reactive
python eval.py runs/reactive/deploy.pt --episodes 4096
```

论文表 I 用 3 个种子、每种子 4096 回合。正式比较需为各方法用相同的三个训练种子分别训练，例如 42、43、44，使用 `--seed` 和独立输出目录，学生默认继承教师种子。按种子配对评估，保持评估并行数和评估种子相同。汇总三个独立成功率的均值和标准差。仅改变评估种子无法替代独立训练。

## 机制与取舍

- `scene.py` 在内存拼接 `assets/` 中的模型。机械臂复制自相邻 `realman_rl_simtoreal/assets/robots/rml63` 的动力学 MJCF、含速度的 URDF 和网格，沿用 132.2 mm 末轴与基座装配排除。手复制自 `revo_dex/assets`，保留 390 g 质量、惯量、网格、自碰撞、5 个触觉组件和 5 组远近端等式耦合。上游为 [RealMan](https://github.com/RealManRobot/rm_models) 和 [BrainCo](https://github.com/BrainCoTech/brainco-description)，再分发前请核对各自许可。法兰同轴直装为假设，未加入未知转接件，位置与四元数可配置。
- 基座系替代骨盆系。去掉双腿、腰、左臂、固定的重力和零基座速度。动作依次为 J1–6、拇指屈伸、拇指对掌、食、中、无名、小指。高斯动作裁至 ±1，积分到累计位置目标，在关节范围内按物理步插值，由原位置伺服做 PD。满幅增量上限 0.02/0.05 rad，再取主动和耦合关节更严格的速度限制。耦合比分别为 1 和 1.155。臂额定限矩为 60/60/30/30/10/10 N·m，手为 1.1/0.5/2/2/2/2 N·m。速度上限作用于目标，碰撞产生的瞬时实测速度不硬裁剪。
- 旋钮绕局部 X 轴转动，弹簧参考为负预载除以刚度，刚度项和预载共同阻碍正转。直线锁舌与旋钮以等式约束耦合，名义 30° 回缩 12 mm，物理锁孔有挡板、侧壁和间隙。门扇绕竖直铰链运动。没有按角度开关碰撞或写门角的逻辑。门框通过固定整回合的 mocap 位姿设置相对安装变换，门扇、旋钮、锁舌仍是受力自由度。旋钮使用连续轴对称椭球，轴向比作为形状标识，未拟合四款实物 CAD。旋钮总成等效惯量和转轴阻尼为假设值。
- `env.py` 每步取拇、食、中、无名指 touch 与 distal 网格上距触点中心 12 mm 内的旋钮外缘接触。按 geom 顺序还原指对物施力，椭圆摩擦锥前 3 个约束分量变换到世界系、求和、转到指腹系。拇指局部 +Z 和其余触片局部 +X 作为传感器外法线。先逐分量限幅 ±20 N，再一阶低通、模长 ≤0.1 N 归零。保留 n、atan2(切向模长,n)、sinφ、cosφ，切向模长 <1e−6 N 时方向两项归零。每回合清空滤波状态。触觉标定、时响、失效按回合固定，锥坐标噪声和丢帧逐步采样。二值信号使用接触位并共享掉线机制，切向消融在带噪时对切向幅度和方向作极坐标扰动。
- 普通输入仅为 12 个实测主动角、12 个累计目标、对应触觉和 7 个旋钮几何量（中心、轴向、半径）。不含物理参数、接触标签之外的机制状态或真值速度。普通几何来自仿真，带噪时模拟估计误差。特权 14 维按公式 11 组织为刚度、预载、滑动和扭转摩擦、门质量、手驱动平均 Kp/Kd/限矩、形状、力臂、门角、旋钮角及二者角速度。
- `policy.py` 用三帧普通输入与 8 维 tanh 教师潜变量联合训练 Actor 和 Privileged Encoder。非对称 Critic 额外看到特权量和主动关节速度。PPO 使用 GAE、剪裁目标与 KL 提前停止。第二阶段只更新 Adaptation Encoder。学生用含当前帧的 100 帧历史生成潜变量和在线动作，教师只提供监督标签，冻结的动作标准差用于探索。部署只需普通帧。历史用首帧填充，每次保存 100+32 帧，滑窗共享存储，抽取小批量时才物化窗口。1024 环境下原始缓冲约 24.2 MiB。
- 四指到旋钮圆周距离的指数均值作为接近奖励。旋钮与铰链只奖励超过本回合历史最大值的部分，分别封顶 60°/30°。在无效抓取时也更新历史峰值。基于噪声前感测区接触，拇指加至少两指权重 1，加一指权重 0.25，其余 0。铰链增量还要求当前旋钮达到解锁角。动作和动作差分的平方和始终扣分。评估 G 要求完整抓取连续 50 个控制步，S 要求同样的持续抓取且此时门角严格大于 15°。不以单独的历史角度峰值判成功。CSV 角度是逐回合最大值，单位为度。
- `config.yaml` 保存训练、对照和随机化参数。domain 三元组依次为固定值、均匀下界和上界。半径、轴向比、高度跨度、刚度、预载、滑动摩擦、力臂和门质量使用论文范围。同步修改碰撞体包围盒、门板惯量、锁舌位置及派生常量。扭转摩擦、驱动与传感器扰动幅度、初始姿态、锁体尺寸、奖励权重、滤波系数、网络宽度、优化器、归一化和安全阈值未公开，取值见配置及实现。真机驱动与触片没有重新标定。
- [论文 V-A](https://arxiv.org/html/2611.18976v1#S5.SS1) 使用 8192 环境、200 Hz 物理、50 Hz 控制、20 秒回合（含 3 秒静置）。本机保留控制和时长，物理改为 500 Hz。静置期间真实积分并积累观测历史，不用无效动作更新 PPO。控制采样时关节越限或耦合误差超过 0.15 rad，或锁舌越限、传动误差超过 2 mm 则安全终止，该回合计失败。终止后仅停放失效世界，后续帧不训练，整批到时一起重置。接触容量溢出或非有限值会报错。

## 本机验证与建议预算

[runs/verified](runs/verified/) 保存了改用 fixed_v2 系数前的短训结果。RTX 3060 Laptop 6 GB、Python 3.11、CUDA 版 PyTorch 2.14.1、mjlab 1.6.2、MuJoCo 和 MuJoCo Warp 3.11.0。短训为功能与容量验证，不能据此推断正式成功率。

1. [物理与方法检查](runs/verified/check.txt) 中，给门轴施加 1 N·m 测试负载 0.4 秒，闭锁约 0.242°，另加 0.75 N·m 旋钮测试力矩后约 59.53°。验证了锁舌位移、触片正向压缩、静置、目标限速、进度峰值和嵌套指标。加载与合成指标测试只在 check.py 中，训练和评估没有这些外力。另用离线运动学检查确认名义几何有四指同时覆盖感测区的构型，也能到达门开 16°、旋钮转 35° 的静态构型。这只证明可达。
2. 512 个随机世界的满速合指压力测试中，200 Hz 下各环境最大耦合误差的中位数约 0.256 rad，改回本地模型的 500 Hz 和摩擦阻抗比 10 后约 0.028 rad。保留耦合比和伺服限矩，收紧耦合与关节限位的求解阻抗。初版锁舌传动在碰撞时偏软，已将传动与机械限位的求解时间常数收紧到 4 ms，保留 2 mm 安全阈值。1024 环境 PPO 最后一个完整回合批次中 1 个安全终止。
3. [Oracle 日志](runs/verified/oracle/train.csv) 覆盖 3 次无噪声和 27 次带噪更新，共 968,703 个有效样本。[TConv 日志](runs/verified/adapt/train.csv) 覆盖 12 次在线更新加一次续训，共 425,984 个样本。冻结网络逐张量相同，部署文件没有教师与 Critic。GRU 的反向传播按 512 窗口分块累积梯度，保持完整批次均值后再执行一次 Adam 更新。七种配置都经过前向与反向检查。未跑完整的多种子对照实验。
4. [部署评估 CSV](runs/verified/adapt/eval_policy_dr_noisy_1000_32.csv) 使用随机物理、带噪观测和种子 1000。32 个回合中 G 和 S 均为 0，安全终止为 0。旋钮与门板的回合峰值均值分别为 7.085°、0.261°，单回合最高分别为 36.439°、1.266°。偶然转动不足以说明学会抓取。[回放](runs/verified/rollout.mp4) 是首回合，960×640，25 fps，20 秒。

可在本机直接重放短训权重或复测评估。

```bash
python eval.py runs/verified/adapt/deploy.pt --episodes 32 --seed 1000 --csv runs/recheck.csv
python eval.py runs/verified/adapt/deploy.pt --render --episodes 32 --seed 1000 --csv runs/replay_eval.csv
```

并行度对比使用各自前 10 次 PPO 更新，均在第 3 次结束后打开噪声。SPS 以有效主动控制样本除以壁钟时间，计入重置、静置、推理和优化，排除初始化和首次编译。显存是日志点采样的全卡已用量最大值，含桌面、CUDA 上下文和 Warp 分配。另有 torch_peak_mib 记录 PyTorch 峰值。接触密度、温度与功率会影响速度。

| 并行数 | 前 10 次更新有效样本 | 平均 SPS | 全卡已用 MiB |
|---:|---:|---:|---:|
| [512](runs/verified/bench512/train.csv) | 163,840 | 14,272 | 971 |
| [1024](runs/verified/oracle/train.csv) | 327,680 | 21,388 | 1,611 |
| [2048](runs/verified/bench2048/train.csv) | 655,360 | 28,591 | 2,753 |

默认 1024，给长回合接触和第二阶段留余量。2048 的前段吞吐更高，固定更新次数时采样量也会翻倍。1024 的 30 次 PPO 更新含一次完整带噪回合批次，平均 16,746 SPS，1,615 MiB。TConv 首次 12 次更新为 15,375 SPS，2,077 MiB。GRU 的 2 次功能测试为 14,235 SPS，2,403 MiB。

建议从固定环境 100 次更新检查训练状态，再从头跑随机化训练。正文给出教师 12,000 次更新，图 5 在约 6000 次开启噪声，因此默认取 6000+6000。按 1024 个世界、32 步 rollout、回合末截短估算约 3.87 亿个主动样本，实际会因提前终止略少。学生按论文取 2 亿样本。直接外推约 6.4 小时和 3.6 小时，密集接触下可能明显变慢。论文未给出每次更新采样长度，并行数也不同，更新数相同并不保证与论文采样量相同。

先看完整回合的 G、S、failed 及角度分布。若 G 长期为零，优先排查手指覆盖、动作尺度、接近奖励和优化稳定性。若 G 上升而 S 停滞，再查打滑、旋钮弹簧负载和锁舌误差。建议用多个独立种子确认趋势。保留真实接触、额定驱动上限及同一对照预算。

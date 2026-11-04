---
title: SuperMimic：用可微 World Model 扩展人形全身控制
type: paper_note
topic: model_based_rl
status: draft
importance: high
updated: 2026-11-04
tags:
  - model-based-rl
  - humanoid-whole-body-control
  - motion-tracking
  - differentiable-world-model
  - bptt
---

# SuperMimic：用可微 World Model 扩展人形全身控制

## 精简版

### 一句话结论

SuperMimic 把人形全身 motion tracking 从“PPO + 海量仿真 rollout”换成“学一个共享的可微动力学模型 + 在其上做 H=32 的 BPTT actor-critic”，在单张 H100、3 小时内超过 SONIC 发布 checkpoint 的 return（论文称 GPU-hours 降低 >1000×）；方向有说服力，但 1000× 是跨硬件、跨数据量、跨实现的比较，且所有评测都在训练动作集和平坦地面的仿真里。

### 核心方法

1. 循环三步：当前策略带动作噪声在 MuJoCo Warp 采集 transition → 用 k=8 步自回归窗口拟合确定性世界模型 $f_\omega$ → 冻结 $f_\omega$，在 replay 状态上 imagine H=32 步，对 $\hat J(\theta)$ 做 BPTT。
2. 世界模型以 per-episode sim context $\xi$（摩擦、标定偏差、躯干质心）为条件，预测无噪声观测；传感器噪声在模型外重新加入。
3. 终止用概率 $\hat d_t$ 做可微 survival weight；critic 负责 H 步之后的回报。
4. 一个 policy 通过 per-interface encoder + 共享 decoder 支持下游目标（如速度命令）。

### 关键结果

- 3 h/1×H100 超过 SONIC checkpoint 的 return（0.90），论文算账为 >50× 墙钟、>1000× GPU-h（Fig. 3a，§4.1）。
- 受控对照（LAFAN1，同动作/奖励/网络）：SuperMimic 1.2 h 到 0.82，PPO-Sim 18 h 内 1/4/8 GPU 仅 0.60/0.70/0.72（Fig. 4a）。
- 无 critic 时 H≤16 训练失败；有 critic 时 H=16 即可，且推力恢复行为不同（Fig. 4b,c，§4.3）。
- 264× 数据长度下 8 步预测误差基本不增（Fig. 3c）。

### 主要限制

- 只在仿真训练动作集上评测，无泛化到新动作的结论。
- 仅平地、无物体/地形；世界模型只学仿真数据，不是真实世界模型。
- 对 SONIC 的比较混杂了数据量、GPU 型号和实现；无 seed 方差。
- 真机只展示 4 个动作，无成功率统计。

### Takeaway

> 当任务动力学在样本间共享、奖励稠密时，学到的可微 world model 可以把“昂贵的黑盒采样”换成“便宜的一阶梯度”；真正起作用的是一阶梯度（64× 更少 imagined steps）而不只是 rollout 更快。

---

# 完整版

## Metadata

- Authors / venue / year: Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, Koushil Sreenath；UC Berkeley；CoRL 2026
- Paper / code: arXiv:2610.28480；https://supermimic.github.io
- Task and setting: Unitree G1 人形全身 motion tracking；MuJoCo Warp；BONES-SEED（过滤后 129,514 clips，264.56 h）与 LAFAN1
- Reading date: 2026-11-04

## One-sentence Verdict

> 论文事实：用在线拟合的可微动力学模型替代 PPO 的黑盒采样梯度，使大规模 motion tracking 在单 GPU 上可训练；分析推断：成立的核心是“稠密奖励 + 共享刚体动力学 + 短视野 + critic”，其外推到有地形/物体/稀疏奖励的任务尚未验证。

## Key Figures

![Figure 2: SuperMimic training loop](SuperMimic_论文阅读笔记-assets/figure-2-training-loop.png)

**读图：** 采集、拟合、改进三步共用一个 replay buffer。采集阶段策略冻结并加噪；拟合阶段 $f_\omega$ 在 k 步窗口上自回归，用的是日志动作；改进阶段 $f_\omega$ 冻结，梯度经 $\hat s_t$ 与 $a_t$ 回传到 $\pi_\theta$。注意关键细节：策略看到的是 $\hat{\bar o}_t+\eta_t$，即模型输出的无噪观测加外部采样的噪声。这是架构示意图，不是有效性证据。

![Figure 3: compute scaling](SuperMimic_论文阅读笔记-assets/figure-3-compute-scaling.png)

**读图：** (a) 横轴为对数 GPU-hours，SuperMimic 约 1 GPU-h 附近越过 SONIC 的 0.90 虚线。(b,c) 数据 1→264 h，到目标 return 的 GPU-h 明显亚线性，预测误差在 0.007–0.011。证据边界：SONIC 只有发布 checkpoint 的单点，没有曲线；(b,c) 没有 seed 误差棒，预测误差经“预设名义误差”归一化，且数据点只有 4 个（1/7/40/264 h）。

![Figure 4: PPO-Sim comparison and critic ablation](SuperMimic_论文阅读笔记-assets/figure-4-ppo-critic.png)

**读图：** (a) 是全文最干净的对照：同动作、观测、奖励、网络与评测，仅换梯度来源。(b,c) 扫 H：无 critic 时 H=8/16 不达标，H=64→128 时间近乎翻几倍且最终 return 下降。证据边界：仅 LAFAN1（2.45 h），且 PPO-Sim 使用 BeyondMimic 的超参，未单独调优。

## Problem and Baseline

- **Problem:** 大规模 motion tracking 需要覆盖大量动作，现有路线要么蒸馏 per-clip 专家（有损），要么用集群 PPO 硬训单一策略（SONIC：128×L40，约 21,000 GPU-h）。
- **Baseline pipeline:** BeyondMimic 风格奖励 + PPO，直接在仿真里采样估计策略梯度。
- **Exact delta:** 梯度来源由“似然比 + advantage”改为“穿过学到的动力学的一阶解析梯度”；同时做了若干适配（去自碰撞惩罚、关节限位 −10→−2、不做根速度扰动、不对末端偏差终止、K=10 未来帧目标）。

## Method

### Data flow

1. 策略 $a_t=\pi_\theta(o_t,g_t)$ 加 $\epsilon\sim\mathcal N(0,0.1^2)$ 在 4096 个环境中采集，旧数据被替换（每环境 1000 步）。
2. 世界模型：$\hat s_{t+1}=f_\omega(\hat s_t,a_t,\xi)$，另有 reward/obs/termination head，MLP 2048×3。
3. 世界模型损失：
$$\mathcal L_{WM}=\mathbb E\sum_{j=1}^{k}\big[\|\hat s_j-s_j\|^2+(\hat r_j-r_j)^2+\|\hat{\bar o}_j-\bar o_j\|^2+\mathrm{BCE}(\hat d_j,d_j)\big]$$
4. 策略目标：
$$\hat J(\theta)=\mathbb E\Big[\sum_{t=0}^{H-1}\gamma^t\hat c_t\hat r_{t+1}+\gamma^H\hat c_H V_\psi(\hat s_H,g_H,\xi)\Big]$$
其中 $\hat c_t$ 是可微 survival weight。critic 用 imagined 轨迹上的 GAE 目标训练。

### Objective and supervision

- Inputs / outputs: 10 帧本体观测 + 10 帧未来参考 → 29 维关节 setpoint。
- Main losses: $\mathcal L_{WM}$、$-\hat J$、critic MSE。
- Training-only components: 世界模型、critic、action noise、return-based reset sampling（50% 均匀 / 40% 低回报 bin / 10% 历史权重）。
- Inference-time components: 仅 encoder + decoder 策略。

### Assumptions and inductive biases

- Explicit assumptions: 动力学与采集策略无关，因此旧数据可复用；世界模型确定性，随机性来自已知的 $\xi$ 与噪声。
- Hidden assumptions: 状态 $s$ 含仿真特权信息（接触、速度等），模型在仿真可观测的全状态上预测；奖励稠密平滑，所以 H=32 的短视野梯度有信息。去掉根速度扰动，是因为确定性模型无法拟合状态不连续——这意味着训练鲁棒性被放弃了一部分。
- Possible shortcuts or leakage: 评测动作即训练动作，“0 失败”衡量的是覆盖而不是泛化（Appendix F.2 明确承认）。

## 关键与非常规结果

1. **一阶梯度本身贡献巨大，而非只是更快的 rollout。** PPO-WM（PPO 跑在同一世界模型上）要多约 64× 的 imagined steps 才到同样的 return（Fig. 5b）。*为何值得记录：* 把收益从“模型更快”隔离到“梯度估计方差更低”；认知更新：MBRL 在此的价值主要来自梯度类型。
2. **Critic 的作用不在名义 return，而在扰动恢复。** 无 critic 与有 critic 在 H=32 达到相近 return，但 0.5–4 m/s 推力下，无 critic 策略持续踉跄、4 m/s 摔倒，有 critic 在 0.5–2.4 s 内稳定（§4.3）。*为何值得记录：* 名义 tracking return 掩盖了行为差异；SuperTrack/ControlVAE 式无 critic 目标偏短视。
3. **更长视野不更好。** H 从 64 到 128，达标时间近乎翻几倍、最终 return 下降（Fig. 4b,c）。认知：BPTT 越长梯度越差，critic bootstrap 比长展开划算。
4. **PPO 加 GPU 几乎无效。** PPO-Sim 4→8 GPU 只从 0.70 到 0.72（Fig. 4a），说明瓶颈在样本效率而非吞吐。
5. **SONIC 整组失败而 SuperMimic 只零星失败。** SONIC 失败所有 44 个翻转、22 个侧滚、8 个舞蹈动作；SuperMimic 3 h 后 25 个，9.8 h/2GPU 为 0（Table A.8）。*注意：* 这是 SONIC 的发布 checkpoint 在 SuperMimic 的终止准则下评测；SONIC 自己的准则不含朝向项且口径不同。
6. **RL 速度 encoder 胜过蒸馏：650/672 vs 15/672，中位相对误差 0.16 vs 0.49（§4.5, App. G.2）。** 蒸馏版在高转速平移命令上摔倒，因参考库几乎没有这类数据。*限制：* 单 seed，且论文自认为是初步研究。

## Evidence Audit

| Claim | Direct evidence | Controls / ablations | Assessment |
|---|---|---|---|
| >1000× GPU-h 优于 SONIC | Fig. 3a，§4.1 | 数据少 2.3×、H100 vs L40 峰值（fp32 0.74×、tensor 5.5×）已披露 | 量级可信，但精确倍数为跨实现估计；SONIC 数据 611 h 含非公开部分 |
| 优于同设置 PPO | Fig. 4a | 同动作/奖励/网络/评测，PPO 环境数还更多 | 强，仅 LAFAN1 小数据；PPO 超参未专门调优 |
| 世界模型误差不随数据增长 | Fig. 3c | 仅 4 个数据规模点，无 seed | 中等；指标经归一化，且在线策略 rollout 上测，分布随策略变化 |
| 一阶梯度而非速度带来收益 | Fig. 5b | PPO-WM 四种 batch 配置 | 较强，仅 LAFAN1 的 walk/run/sprint 子集 |
| 真机可迁移 | Fig. 6 | 无 | 弱：4 个动作，无成功率、无对比基线 |
| 稳定性 | “几个 seed 很稳定” | 图中不报方差 | 未验证 |

## 失败模式与实践成本

- **最可能失败：** 带地形/物体/接触切换的任务、稀疏奖励、需要根速度扰动训练鲁棒性的场景（确定性模型无法拟合不连续）。（分析推断）
- **自碰撞惩罚被移除**，理由是确定性策略无法利用噪声 hack；真机上自碰撞是否出现，论文未报。（待验证）
- **实践成本：** 需要 MuJoCo Warp + GPU；世界模型是 2048×3 的 MLP，参数/内存可控，但 H=128 已占满 H100 显存。
- **仿真器依赖：** 梯度来自学到的模型而非仿真器，因此不要求仿真可微；代价是梯度只是“surrogate return”的梯度，模型误差会偏置它。

## 与已有笔记的联系

- 与 Dreamer 系列的区别：这里不是潜空间想象，而是在已知的物理状态上学动力学；梯度是解析的（BPTT），不是 REINFORCE/actor-critic on latent。参见 [[Dreamer技术报告|Dreamer 技术报告]]、[[DreamerV3_技术报告|DreamerV3 技术报告]]。
- 与真实机器人 world model 学习的路线对照：[[DayDreamer论文综述与阅读重点|DayDreamer]] 在真实机器人上在线学习，而 SuperMimic 的世界模型只学自仿真。
- 与 PPO 的对照：[[PPO_逻辑重构版|PPO]]，对应本文 PPO-Sim/PPO-WM 基线。

## Open Questions

1. 最关键缺失消融：在含地形/物体的任务或加入根速度扰动时，世界模型误差与策略梯度质量如何退化？
2. 新动作（held-out motions）上的泛化——训练集 0 失败不等于通用控制器。
3. 用真实机器人数据微调世界模型，能否缩小 sim-to-real 并支持系统辨识（作者列为未来工作）。
4. 要推翻作者解释的实验：固定 critic 与 H，在同一世界模型上用 likelihood-ratio 估计器与 BPTT 对比不同奖励稀疏度，检验“稠密奖励”是不是必要条件。

## 相关笔记

- [[Dreamer技术报告|Dreamer 技术报告]]
- [[DreamerV3_技术报告|DreamerV3 技术报告]]
- [[DayDreamer论文综述与阅读重点|DayDreamer 论文综述]]
- [[PPO_逻辑重构版|PPO]]

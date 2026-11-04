# Video Prediction Policy 2: Predict Better, Act Better — 论文精读与证据审计

> **阅读对象：** [arXiv:2610.10270v3](https://arxiv.org/abs/2610.10270) / [原文 PDF（v3，21 页）](https://arxiv.org/pdf/2610.10270v3) / [原文 HTML（含图表和附录）](https://arxiv.org/html/2610.10270v3)  
> **作者：** Yanjiang Guo 等，Robotera / 清华大学 / HKUST(GZ) 等。v3 发布于 2026-10-13。  
> **代码与权重：** [roboterax/video-prediction-policy-2](https://github.com/roboterax/video-prediction-policy-2)  
> **阅读依据：** [Colorfu1/Skills/paper-reading/SKILL.md](https://github.com/Colorfu1/Skills/blob/main/paper-reading/SKILL.md) 及其 `prior-knowledge.md`、笔记模板。  
> **标记约定：**【论文事实】为原文明确陈述或表格数字；【分析推断】为基于证据的独立判断；【待验证】表示尚缺必要消融或实现证据。

# 第一部分：精简版

## 一句话结论

VPP2 的主要贡献不是发明新的 Action Head，而是**先用完整操作事件（event-level）和细粒度文本监督改造视频世界模型，再蒸馏成单步短时域视觉规划器，最后用尽量少破坏视频表征的方式训练动作专家**。其跨任务结果很有价值，但尚不能证明收益主要来自“推理时生成未来视频”，或区分 event-level 与 detailed caption 各自的因果贡献。

## 核心方法

1. **Stage 1 — 让视频模型“读懂并完成事件”：** 采集机器人、人手和一般操作视频；按 1–12 秒的完整子任务切段；为目标物、左右末端执行器、操作过程和相机视角生成详细 caption；从 Wan2.1-I2V-14B 出发做 event-level flow matching 续训（Section 2、3.1；Figure 2、4）。
2. **Stage 2 — 把视觉规划变成固定时长、单次前向：** 对视频目标改为固定时间尺度（机器人 8 秒、人手 2 秒），再用 consistency distillation 压缩视频生成的采样次数；不是把动作 diffusion 也压成一步（Section 3.1；Eq. 4、5）。
3. **Stage 3 — 从预测未来恢复动作：** 0.9B Action DiT 通过 MoT 访问视频 DiT 的 KV cache，将预测视频 latent 转换为动作 chunk；动作训练早期冻结视频主干，并主要使用 LoRA 做适配，降低损害视频先验的风险（Section 3.2；Figure 4）。

## 关键与非常规结果

- **真正有指向性的同家族对照：** 机器人操作视频指令遵循率，VPP2 **90%**，Fixed-Step 对照 **42%**；人手场景 **80% vs 48%**。但 caption、分段、训练数据和模型预算是否严格逐项对齐，论文未给充分拆解（**Table 2，PDF 第 7 页**）。
- **机器人闭环证据：** 在训练时见过的 ALOHA 机器人本体上，10 类未见任务均值成功率 **58.5%**，π₀.₅ **40.0%**，Fast-WAM **20.5%**；但 Fold 子项 **70%**，低于 π₀.₅ 的 **80%**（**Figure 8，PDF 第 8 页**）。
- **泛化对照不能只看视频模型：** LIBERO-OOD **63.9%**，较专门针对泛化的 Temporal Ratio **59.4%** 只高 **4.5 个百分点**；相比 Fast-WAM **9.4%** 的提升大，但不应称所有强 baseline 都落后 50+ 个百分点（**Table 3，PDF 第 8 页**）。
- **总榜藏着明显弱点：** RoboDojo 综合成功率 **32.26%** 领先，但其 **Open 只有 4.08%**，低于 GPT-6-Astra 的 **31.00%**；随机扰动 Rand **12.56%**，也低于该对照的 **28.33%**（**Appendix Table 9，PDF 第 21 页**）。

## 主要限制

- **机制归因不足。** Event segmentation、detailed captions、大规模 manipulation pretraining、单步视频蒸馏、LoRA 保护和多源数据同时变化；缺少统一预算下的因子消融。
- **未证明未来视频的在线必要性。** VPP2 在推理时保留一步未来预测，但没有展示遮挡、替换或打乱 future video KV 后的控制退化，也没有与“训练预测视频、推理去掉未来分支”做同设置比较。
- **零样本定义需要收紧。** ALOHA 测试任务未见，但机器人**本体已见**；LIBERO/RoboDojo 是 benchmark-specific post-training 后的 OOD 评测，而非任意新本体的零训练部署。
- **效率与可靠性信息不足。** 论文报告视频 ~0.12s + 动作 ~0.10s、每 chunk ~0.22s，但未同时给明示硬件、端到端 VLM 规划延迟、各评测配置的 latency 分布或统计方差（Section 3.2）。

## Takeaway

> **可迁移的思路**是：在机器人行为监督本身多模态、文本过粗时，先将视频目标和语言对齐到“完整可辨认的子任务事件”，再针对实时控制将时序重采样并蒸馏；**仍待证明**的是：更好的视频预测究竟通过何种中间变量提高闭环控制，而不是只提供更强的联合预训练表征。

---

# 第二部分：完整版

## 0. 阅读坐标与最强 baseline

**研究问题。** 输入当前观测（可多相机）和自然语言指令；输出后续动作 chunk，追求未见操作指令、未见任务组合和分布变化下的闭环成功率。VPP2 希望同时保住视频模型的 open-ended 操作语义与动作控制能力。

**直接比较对象按问题分三层：**

- **视频预测层：** Wan2.1-I2V-14B（基础模型）、LVP（同类操作续训）、Cosmos3-16B / 64B，以及关键内部消融 VPP2-Fixed-Step。此处比较视频**语义指令遵循率**，不是机器人成功率。
- **真实策略层：** ALOHA 10 类未见任务，对照 π₀.₅、Fast-WAM-14B。此处测真实闭环成功率，但机器人本体已在训练中见过。
- **仿真策略层：** LIBERO-ID/Pro/OOD、RoboDojo；均涉及标准任务数据上的 post-training。对照训练资源、额外大模型预训练规模及输入规格并不必然完全相等。

**和传统 VLA、WAM 的确切差异：** 常见 VLA 从 `(obs, language)` 直接回归/生成动作；WAM 在训练或推理中使用 future video。VPP2 将视频训练先单独做成“操作事件理解”，控制时则保留**固定时长的一步视频 latent**，由动作 DiT 读取。是否一定优于无未来推理的 WAM，原文没有干净的对照。

## 1. Key Figures（原文图，已阅读；在线热链而非重绘）

![Figure 2：数据分段、末端执行器与对象指代、caption、多相机拼图；arXiv v3 原图](https://arxiv.org/html/2610.10270v3/fig2_2.png)

**读图 / Figure 2（PDF 第 3 页）：** 重点不是图像增强，而是把“下一段视频到底要执行什么动作”尽量说清楚：删除首帧看不到末端的 clip；指明 left gripper、left steel cup、leftmost yellow box；多相机视角拼接。它解释了训练目标如何降歧义，却**不能单靠这张架构/示例图证明**其对成功率的独立贡献。

![Figure 4：Event pretraining → fixed video chunk & distillation → Action DiT；arXiv v3 原图](https://arxiv.org/html/2610.10270v3/fig4_3.png)

**读图 / Figure 4（PDF 第 5 页）：** 三阶段数据流最直观。绿色 token 属于视频分支，紫色 token 属于动作分支；右侧 attention mask 显示 Action DiT 可访问视频表示。注意 **Stage 1 的 event 时间间隔与 Stage 2 的 fixed-horizon 完全不同**；所谓 one-step 是视频 diffusion/flow 的采样压缩，不是动作解算一步。

![Figure 8：ALOHA 10 类任务细分对照；arXiv v3 原图](https://arxiv.org/html/2610.10270v3/fig10.png)

**读图 / Figure 8（PDF 第 8 页）：** 58.5% 均值背后，Fold 是反例；Open、Pour、Close 等子任务有非对称收益。表中未展示误差条或跨随机种子方差，不宜过度解释 5–10 个点的单子项差异；主要可确认总体闭环优势存在。

![Figure 1：论文的“复杂指令 → 多模态未来”假说及 headline 结果；arXiv v3 原图](https://arxiv.org/html/2610.10270v3/fig1_0926_scientific_colors_checked.png)

**读图 / Figure 1（PDF 第 1 页）：** 这是“为什么完整事件 + 具体语言可能改善语义到轨迹映射”的概念图，兼展示汇总指标。**左下的多模态到单模态分布只是作者机制假说的可视化，并非实测条件熵或可辨识性结果。**

进一步值得打开但没机械复制的证据：**[PDF 第 9 页 Figure 9（有/无 VLM 子任务规划）](https://arxiv.org/pdf/2610.10270v3#page=9)**、**[PDF 第 21 页 Appendix Table 9/10（RoboDojo 分类与负结果）](https://arxiv.org/pdf/2610.10270v3#page=21)**。

## 2. 数据处理：能力边界很大程度在此决定

### 2.1 数据构成及选择偏差

【论文事实，Section 2，Table 1】数据来自机器人（OXE、DROID、RoboMIND、双臂平台等）、人手（EgoDex、Ego4D、EPIC-KITCHENS 等）以及过滤后的通用操作视频。**超过 80%** 为有相近视角/操作结构的第一人称双臂数据、人手和 humanoid 操作。

【分析推断】“跨本体泛化”是一个容易被高估的词：大比例同视角、近似操作结构可能形成很强、同时也有限的归纳偏置。对固定工位与双臂操作很有价值，不等于对任意第三人称 camera 或新机械结构不变。

### 2.2 Event segmentation 与 caption

【论文事实，Section 2；Appendix A.1】先去掉损坏轨迹/相机失败/不连续；用 EE/手部速度极小值、夹爪张合等启发式事件边界，再让 VLM 合并调整，形成约 **1–12 秒**的完整子任务。Caption 需包含动作、执行器、目标对象、相机视角和移动。首帧不见执行器的坏样本会过滤。

【分析推断】给模型的监督从 `把它放过去` 变成 `左臂夹住左侧不锈钢杯并放到最左黄色盒中`，训练目标末态明确，可能减轻未来视频条件生成的模式歧义。但同时依赖**对象能明确指认、目标在首帧可见、分段质量好**等条件；VLM 误标、遮挡、超长运动、频繁相机切换是潜在 failure modes。

### 2.3 动作的坐标统一与 camera 拼图

【论文事实，Section 2；Appendix A.2，Eq. 6】对于数据集 $d$：

$$
\widetilde{T}_d=A_dT_dB_d,\qquad T_d\in SE(3).
$$

- $T_d$：原数据集世界系 $W_d$ 到其末端执行器系 $E_d$ 的位姿；
- $A_d$：将不同世界坐标系变换到约定工作空间；
- $B_d$：统一末端原点和轴方向；
- $\widetilde T_d$：规范化后可供跨数据集学动作的末端位姿。

主要 RGB 观测位于 **T-shaped 复合图左侧**，右侧上下两个辅助相机；缺视角填黑色占位。【分析推断】这类几何/输入对齐是跨数据混训的关键工程前提，收益未在原文独立量化。迁移到单臂 7D / EEF pipeline 时最应注意坐标变换，而非照抄 T-shaped 多视角。

## 3. 三阶段训练逐个还原

### 3.1 Stage 1：Event-level Flow Matching（Eq. 1–3，Figure 4）

对于一个完整事件 $\tau=(o_0,\ldots,o_T)$，采样 $N$ 个覆盖全事件的未来帧：

$$
\mathbf y_{\mathrm{event}}=(o_0,o_{\lfloor T/N\rfloor},o_{\lfloor 2T/N\rfloor},\ldots,o_T).
$$

因为 $T$ 会变化，采样间隔会变化。这使**监督语义是“从当前帧到事件完成”**，而非“无论任务是否做完都预测接下来固定 2 秒”。视频 VAE 的 latent：$x_1=\mathcal E(\mathbf y_{\mathrm{event}})$，噪声 $\epsilon\sim\mathcal N(0,I)$，flow 时间 $s\in[0,1]$：

$$
\mathbf x_s=(1-s)\epsilon+s\mathbf x_1,
$$

$$
\mathcal L_{FM}(\theta)=\mathbb E\left[\left\|v_\theta(\mathbf x_s,s,c)-(\mathbf x_1-\epsilon)\right\|_2^2\right].
$$

$c=(o_0,\text{详细子任务描述})$。训练 Wan2.1-I2V-14B；目标 49 帧、$416\times240$，**30k 步、global batch 1024、lr $10^{-5}$**。【论文事实，Section 3.1】

**最核心的逻辑：** flow matching 损失本身不新；**目标抽样的语义粒度**（完整事件）和**强约束 caption** 才是这篇论文的核心变化。【分析推断】模型也可能更善于“语言要求的结果态”，并不意味着学到了可控制的物理动力学，需动作干预和闭环来验证。

### 3.2 Stage 2：固定未来窗口 + 单步视频生成（Eq. 4–5）

Event 模型预测的帧间真实时间尺度不固定，不方便动作同步。于是取固定秒数 $H$，帧率 $f$，$\delta=fH/N$：

$$
\mathbf y_{\mathrm{chunk}}^{(t)}=(o_t,o_{t+\lfloor\delta\rfloor},\ldots,o_{t+\lfloor N\delta\rfloor}).
$$

【论文事实】人手预测 $H=2$ 秒，机器人预测 $H=8$ 秒；继续用相同 flow matching loss 做 chunk-level post-training。接着 consistency distillation（Section 3.1，Eq. 5）：

$$
\mathcal L_{CD}=\mathbb E\!\left[\lambda(s,s')\left\|F_\theta(x_s,s,c)-\mathrm{sg}\left(F_{\bar\theta}(\hat x_{s'},s',c)\right)\right\|_2^2\right].
$$

这里 $F$ 表示从给定 flow 时间回到最终干净视频 latent 的预测函数，$\bar\theta$ 是 EMA teacher，$\hat x_{s'}$ 是 teacher 从 $s$ 积分至 $s'$ 的状态，`sg` 禁止 teacher target 的梯度。取 $s'=1$ 的概率为 0.5。推理用 $F_\theta(\epsilon,0,c)$，将**未来视频的多步生成**压成**一次前向**。

**不应混淆三个时间概念：** 8s 是**预测未来跨度**；~2s 是**动作 chunk 时长**（Figure 4）；0.12s 是**报告的视频模型计算耗时**（Section 3.2）。8s 未来不意味着模型一次执行 8s 动作。

### 3.3 Stage 3：MoT + Action DiT（Section 3.2）

【论文事实】Action Expert 为新初始化的约 **0.9B 参数 DiT**，在统一动作坐标、双臂示教数据上训练；使用 MoT，Action DiT 通过条件注意力读取 Video DiT 的预测特征/ KV cache。视频主干在初期动作训练被冻结，随后主要用 LoRA 更新，避免大规模动作优化破坏视频生成先验。

【分析推断】可以把它理解为**隐式 inverse dynamics**：`I_t + instruction -> imagined future video latent z_{t:t+H} -> action chunk`。与“先生成像素再另训 IDM”不同，它直接消费 video model 内部表示；同时也**不是简单的动作条件视频 forward model**：文中视频主要由当前观测与语言驱动，动作专家去求能实现该未来的动作。

**需要验证的信息流：** 视频 latent 里哪些特征是真正的目标与可执行几何，哪些只是更多 manipulation pretraining 带来的通用表征？若替换未来视频 KV、打乱帧顺序或不计算未来视频仍不影响成功率，“规划器因果作用”的解释就会受到挑战。

### 3.4 推理时间、VLM 高层规划的边界

【论文事实，Section 3.2–3.3】视频 17 帧、$416\times240$，bf16 + `torch.compile` 的报告开销为 **~0.12s**；动作 DiT 5 次 denoising **~0.10s**；每 chunk **~0.22s**（模型端）。可选 VLM 高层规划输出详细子任务并维护高层状态。

【分析推断】这不是含相机抓取、历史编码、VLM inference、机器人 IO、模型 cache 更新的**整套系统实时延迟**。官方公开评测配置在一些基准还采用不同动作 denoising 步数（如 10 Euler steps），因此论文报告数字不宜不加条件地当作开源复现硬件性能。

## 4. Evidence Audit：主要 claim 是否被实验确立？

| 作者 claim | 直接证据 | 可排除什么 / 排除不了什么 | 判断 |
|---|---|---|---|
| 完整 event 更利于跟随语言描述 | Table 2：Robot 90% vs Fixed-Step 42%，Human 80% vs 48% | 同系列对照支持 event-level 的有效性；但未完整剥离 caption、数据切段和预算差异 | **有力但归因仍不完整** |
| 视频模型预训练优于更大通用视频模型 | Table 2：Human/Robot VPP2 80/90%，Cosmos3-64B 70/78%；Figure 6 人类 pairwise | 支持操作指令对齐；GPT 判分样本各 50，对不同数据/模型预训练资源不公平 | **任务效果成立，架构因果不成立** |
| 好的视频未来使机器人行为更泛化 | ALOHA Fig. 8：58.5% vs 40/20.5；LIBERO Table 3 | 跨未见任务闭环表现显著，但未测试关掉或破坏推理时 future latent | **结果成立，中介机制未验证** |
| 大多数泛化基准领先 | LIBERO-Pro 45% vs 11%；OOD 63.9% vs Temporal Ratio 59.4% | 不是在所有 OOD 轴大幅碾压，Spatial 59.3 vs 58.6 | **广度有，幅度不宜一概而论** |
| RoboDojo 是更强通用策略 | Table 4：均值 32.26% vs 22.48%；Appendix Table 9：Open 4.08% vs 31%，Rand 12.56% vs 28.33% | 主要强在标准任务、记忆、精度等；Open 暴露反例，且评测是专门 post-train | **总体成立，通用语义能力论断过宽** |
| VLM planner 增强长时任务 | Figure 9：五类任务 27.6→57.6%，每类 50 次 | Subtask model **重新分段和训练**，并非只额外加一个 planner；样本组有限 | **系统方案有效，无法仅归因 planner** |
| 保留高泛化且具实时性 | Section 3.2：0.22s / chunk；Figure 10 视频单步可生成 | 未报告统一硬件、端到端 VLM 规划时延；未报告原视频模型随 action training 的退化曲线 | **模型级可行，系统级不足** |

### 4.1 三个值得保留的负结果 / 反常数据

**(A) Event > fixed-step 的巨大差距，可能是任务定义变化而不是架构变化。** 若 caption 描述的是完整事件，但 baseline 只看一个短片段且尚未完成目标，那么它可能天然不满足语言评审的“任务完成”。需要对齐输出有效时间或用相同任务可完成窗口再比，否则 Table 2 很难当成纯表示改进的证据。

**(B) 真实 ALOHA 总体领先，但 Fold 类明显不如 π₀.₅。** 这暗示未来视频先验对接触、柔性物体或折叠轨迹不一定普适有利；仅凭 Fig8 不能区分是动力学建模困难还是数据/策略不平衡。论文没有给分任务 bootstrap/方差。【Figure 8】

**(C) RoboDojo Open 4.08%：更好的视觉运动模型 ≠ 更好的开放式指令推理。** 原文自身将高层语言语义理解交给额外 VLM；这与 Full-task instruction 模式下的 Open 弱项是一致线索，但不能由相关性直接推断因果。需要把 High-level planner、prompt enhancement、动作策略分别评估。【Appendix Table 9】

### 4.2 数据、训练与指标混杂

- **大量不同源 manipulation 视频**与 event/caption 一同引入。虽有 VPP2 Fixed-Step ablation，但缺少 same data/same budget 的“event 与 caption 完整 2×2 因子实验”。
- **不同模型的历史预训练不等价。** 论文对 ALOHA 使用相同或重叠的机器人数据子集做 baseline finetuning，但这不足以控制视频 foundation、数据扩展和训练资源的全历史（Figure 8 图注尤其需读）。
- **视频指令遵循测试各只有 50 个图文对，含 GPT evaluator。** Table 2 的 90% 不等于闭环成功率；测试中没有 actionability/几何误差的结构化监督。
- **RoboDojo 的 leaderboard baseline 时间点是 2026 年 9–10 月。** 横向结论受模型训练信息和协议差异约束；测试的 42 项任务是分类基准而不是任意 OOD。

## 5. 与 Fast-WAM / VLA / World Model 的机制关系

### 5.1 对 Fast-WAM 最重要的区别不是“都预测视频”

[Fast-WAM 原文](https://arxiv.org/abs/2603.16666) 指向一个强命题：**视频预测可作为训练辅助目标；推理时未必需要实际生成未来**，这样可以提升效率并避免想象噪声。VPP2 的不同取向是：把视频模型训练到更具操作指令对齐能力，并蒸馏至单步生成，使“推理期想象”重新具有可用时延。

**必须做但原文没做的对照：** 相同 VPP2 视频预训练、动作专家大小、数据与预算：

1. `VPP2 (normal imagined future + KV)`；
2. `No Future (只消费当前 obs / video encoder 表征)`；
3. `Shuffled/perturbed future KV`；
4. 可选 `ground-truth future KV`（只用于诊断上限，不能用于真实部署）。

如果 (1) 与 (2) 几乎一样，那么 WAM 的收益可能主要来自**训练好的 representation**；如果 (3) 明显掉点而 (4) 大幅提升，才更有力地支持 future prediction → policy 的因果链。

### 5.2 和 VLA 的差异

VLA：用跨数据预训练把 language+pixels 直接映射到连续 action。VPP2：先学 language+image 到**可视化未来轨迹 latent**，再由 inverse dynamics 生成 action。好处是多一层运动先验和可视化检查接口；代价是超大视频主干 + 视觉生成的额外成本，并可能对预测误差敏感。

### 5.3 与 ACT / 小数据 LIBERO 实验的相关性

【分析推断】若已有一个小数据 ACT/DP baseline，不宜直接复现 Wan 14B + 大规模视频续训。真正可迁移的 M0/M1 实验是：

1. 用 demo 中的夹爪开合、速度极值等信号，将 20 条示教拆成完整子任务事件；
2. 对同一份数据建立 `固定 20 步 chunk` 与 `event-bounded variable horizon` 训练目标；
3. Caption 或 goal descriptor 按对象、动作和终态建立同级详细标注（与短指令严格对齐）；
4. 测 success、OOD object/position、完成时延与长时间 rollout，**而不是只比 image reconstruction loss**；
5. 在使用未来表示之前先和 `action-only + auxiliary video prediction` 的 Fast-WAM 式训练范式比较成本。

这样研究的是 VPP2 可能可迁移的**监督目标与事件边界**，避免把超大规模模型/数据的提升错归于某个小组件。

## 6. 最关键的缺失消融：两个互补实验

**实验一：Event × Caption 2×2 因子消融（机制归因）**

固定 Wan backbone、训练视频集合、batch/步数、推理输出时长、prompt、蒸馏、action head，划分 `fixed-step vs event` × `simple vs detailed caption`。同时测视频 instruction following（与生成时长/是否完成任务对应）及真实/仿真闭环 OOD 任务；测交互效应而非只测两个极端。如果只有 detailed caption 有效，论文核心变化可能是 language grounding 而不是 event-level prediction。

**实验二：未来预测的中介变量消融（WAM 定义）**

对同一 checkpoint，构造 future KV clean、shuffled、missing、GT diagnostic 组；同时统计未来预测错误类型与相应闭环动作错误、总时延及失败回退。如果视频质量提升**不伴随同难度的闭环收益**，不能把视频评测指标当成机器人规划 proxy。

## 7. 独立评估

| 维度 | 判断 |
|---|---|
| 问题价值 | **高。** 多数据 WAM 的视频先验与控制耦合失效是实在问题。 |
| 机制新颖性 | **中。** 事件级监督、细 caption、consistency distillation、MoT、LoRA 各自已有先例；价值在训练逻辑和组合。 |
| 实验说服力 | **中上。** 有视频质量、真实 ALOHA、LIBERO 两组 OOD、RoboDojo，且附录可发现负结果；但消融不足。 |
| 数据和复现成本 | **很高。** 14B video DiT、大规模多源视频、VLM 数据清洗、高质量动作对齐。 |
| 部署可行性 | **有条件。** 通过单步视频大幅改善扩散式 WAM latency，但模型规模、KV 显存、VLM 延迟、相机和控制链路仍需实测。 |
| 对科研决策的价值 | **高。** 把“事件级训练目标”与“固定控制时域”明确分开，值得用于数据与目标函数设计。 |

## 8. 仍需追问的问题

1. Stage 1 的 event segmentation 和 caption 详细程度，到底哪个是主要增益来源？能否给它们各自单独的闭环消融？
2. 推理时未来视频对 Action DiT 的**边际增益**有多大？如果不用 future latent，像 Fast-WAM 一样只留 auxiliary loss，结果会怎样？
3. Distillation 前后评估的是**视觉质量**还是**物理/可执行性**？有没有与 action error 相关的诊断？
4. 从训练见过的双臂本体换成新机器人时，world/EE 坐标对齐能否替代重训？Open 低分是否来自语言分解不足？
5. 0.22s/ chunk 在何种 GPU、何种 Action DiT denoising 配置和多相机预处理条件下获得？加入 VLM planner 的延迟如何？

## 最终 Takeaway

> 不要只问“世界模型能否画出更真实的未来”；应问“训练目标是否迫使它生成**和指令完成态一致**、能被动作专家有效使用的未来”，然后用**干预 future latent 的闭环消融**证明它确实影响了控制。VPP2 在前半句提供了很强的经验结果，在后半句仍留了关键未解问题。

---

### 原始材料、版本与图像说明

- **事实核验：** 以 arXiv `2610.10270v3` 的完整 HTML/PDF、原文 Figure 与 Appendix Table 为依据；不是二手博客或摘要转述。PDF 共 21 页。图表页码为文档印刷页码。
- **图像边界：** 此笔记中 Figure 1/2/4/8 为 arXiv v3 原图 URL（**联网热链**），未改写科学内容。由于当前环境无法将 arXiv PDF 二进制下载到本地，未能按 Skill 要求生成可离线移动的 150–200 DPI 本地裁剪 PNG / assets 文件夹；请勿将这些远端图误认成本地资产。
- **Source of truth：** [论文 HTML](https://arxiv.org/html/2610.10270v3)、[论文 PDF](https://arxiv.org/pdf/2610.10270v3)、[官方代码仓库](https://github.com/roboterax/video-prediction-policy-2)、[Fast-WAM](https://arxiv.org/abs/2603.16666)。
- **User-provided skill：** [Skill 指令](https://github.com/Colorfu1/Skills/blob/main/paper-reading/SKILL.md)，[认知框架](https://github.com/Colorfu1/Skills/blob/main/paper-reading/references/prior-knowledge.md)，[双层模板](https://github.com/Colorfu1/Skills/blob/main/paper-reading/assets/paper-reading-notes-template.md)。

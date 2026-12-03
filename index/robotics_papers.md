# Robotics Papers Index

Use this index for robotics foundation models, Vision-Language-Action models, Physical Intelligence papers, action tokenization, diffusion policies, flow matching policies, and memory models.

## Action and World Models

- [[Visual Foresight|Visual Foresight]]
  - Topic: Visual Foresight, action-conditioned video prediction, Visual MPC, designated pixel planning, SNA temporal skip connections, CEM trajectory optimization, and robot visual world models.
  - Importance: high
  - Notes: Start here for early visual world-model control, pixel-space prediction, and MPC-style robot planning before latent RSSM methods such as PlaNet and Dreamer.

- [[PlaNet 论文概述|PlaNet 论文概述]]
  - Topic: PlaNet, latent dynamics, RSSM, model-based RL from pixels, CEM planning, MPC, reward model, observation reconstruction, and latent overshooting.
  - Importance: high
  - Notes: Start here for world-model planning from pixels and the RSSM lineage that leads into Dreamer.

- [[Dreamer技术报告|Dreamer 技术综述：从真实经验到潜空间想象，再到可微行为学习]]
  - Topic: Dreamer, Algorithm 1, Equation 1–10, reconstruction world model, RSSM, posterior/prior KL, sparse reward, imagination, $k$-step value, $V_\lambda$, pathwise actor gradient, Advantage, and real-environment interaction.
  - Importance: high
  - Notes: 逻辑重构完整版；按“真实经验与 sparse reward → 世界模型 → 潜空间想象 → Actor/Value 与 PPO 对照 → 真实交互”主线阅读，并核对 Dreamer 原论文公式。

- [[DayDreamer论文综述与阅读重点|DreamerV2 与 DayDreamer：从潜空间想象到真实机器人在线学习]]
  - Topic: DreamerV2 improvements over Dreamer, discrete RSSM latent, KL balancing, REINFORCE/dynamics actor gradients, entropy exploration, real robot online learning, asynchronous actor-learner, locomotion, manipulation, and navigation.
  - Importance: high
  - Notes: 先看 DreamerV2 相比 Dreamer 的改进，再理解其如何通过 DayDreamer 进入真实机器人在线学习。

- [[RL/SmoothRL_论文阅读笔记|SmoothRL：异步执行中的在线机器人强化学习]]
  - Topic: SmoothRL, asynchronous robot policy execution, action chunks, committed/execution/discarded regions, value-gradient truncation, concurrent control, residual online RL, TD3/REDQ, and human intervention.
  - Importance: high
  - Notes: Start here for the training/deployment mismatch created by partial action-chunk execution; distinguish the full action span needed by the critic from the execution-only span that may receive actor gradients.

- [[DreamerV3_技术报告|DreamerV3 技术报告]]
  - Topic: DreamerV3, general world-model RL, discrete RSSM, KL balancing, symlog, twohot critic, return normalization, REINFORCE.
  - Importance: high
  - Notes: Use for DreamerV3 architecture, robust world-model training, distributional value learning, and cross-domain model-based RL.

- [[DreamerV4_技术报告|Dreamer 4 技术报告]]
  - Topic: Dreamer 4, scalable generative world model, causal tokenizer, continuous video latent, Shortcut Forcing, Diffusion Forcing, task-conditioned Agent Tokens, MTP, imagined rollouts, lambda-return, PMPO, frozen BC prior, and offline RL.
  - Importance: high
  - Notes: Start with the global computation graph and train/freeze table; then read the local Shortcut, x-prediction, Agent Token, MTP, and PMPO sections for implementation-level details.

- [[Robot/WAM/WALL-SS_论文阅读笔记|WALL-SS 论文阅读笔记]]
  - Topic: WALL-SS, next-scale autoregression, action-conditioned video, time-scale KV memory, scale-wise dream forcing, visual-dynamics RL, intervention/recovery data, sim-real calibration, and robot policy evaluation.
  - Importance: high
  - Notes: Start here for long-horizon streaming world models that separate bounded memory, self-generated-history training, and on-policy visual alignment; pay special attention to the full-history trade-off and contact-stage optimistic false positives.

- [[UniPi_技术总结|UniPi 技术总结]]
  - Topic: UniPi, video-as-policy, text-guided video diffusion, UPDP, hierarchical video planning, inverse dynamics, generative imitation.
  - Importance: high
  - Notes: Use for video generation as a policy interface and comparisons between visual planning, world models, and direct action generation.

- [[WorldVLA 论文综述(不建议读)|WorldVLA 论文综述]]
  - Topic: WorldVLA, Chameleon, unified action and image tokens, autoregressive VLA, next-frame prediction, action attention mask.
  - Importance: low
  - Notes: Use as a secondary comparison between auxiliary image prediction and closed-loop world-model planning.

- [[DreamZero_Technical_Report|DreamZero 技术报告]]
  - Topic: DreamZero, World Action Model, video-action flow matching, autoregressive chunks, DreamZero-Flash, asynchronous robot control, zero-shot policy.
  - Importance: high
  - Notes: Use for end-to-end policies built on video generation priors and for precise discussion of task-level versus embodiment-level zero-shot generalization.

- [[Robot/WAM/ShadowDancer_论文总结|ShadowDancer 论文总结]]
  - Topic: shadow pairs、cross-shadow prediction、unified dynamics representation、latent action、block-causal video world model、action transfer、interactive rollout。
  - Importance: high
  - Notes: 先看 shadow pairing 与 Table 3 消融（配对与源视频输入大致各占一半增益），再看动作同时由 z 和源视频承载的证据、可识别性假设和真实世界适用边界。

- [[Video/Cosmos3技术报告|Cosmos 3 技术报告]]
  - Topic: omnimodal world model、AR/DM MoT、action representation、forward/inverse dynamics、video-action policy、Physical AI 数据与跨域 action transfer。
  - Importance: high
  - Notes: 观察通用视频生成 backbone 如何通过统一 action/time token 适配 FD、ID 和 robot policy，并与 DreamZero、Dreamer 4 对照其 world-model 边界。

- [[OA_WAM|OA-WAM 论文综述]]
  - Topic: OA-WAM, object-addressable world action model, object slots, address-only attention keys, address reset, world head, robust manipulation.
  - Importance: high
  - Notes: Use for object-centric world-action representations, stable target binding under geometric shift, and the limits of auxiliary world prediction.

- [[WLA_reading_notes|WLA 论文阅读笔记]]
  - Topic: WLA, WLA-0, World-Language-Action model, textual subtask reasoning, physical dynamics, World Expert, Action Expert, flow matching, and test-time scaling.
  - Importance: high
  - Notes: Use for a unified model that treats language-level planning and future-image prediction as complementary next-state representations, while retaining fast action-only inference and optional imagined-future ranking.

- [[Robot/VLA/PI/Flex-Pi_论文总结|Flex-π 论文总结]]
  - Topic: Flex-π, multi-stream world-action model, Wan-2.2 VAE, RGB/pointmap/DINO future prediction, cross-modality forcing, stream dropout, mixture-of-transformers, compute-flexible inference, and dexterous manipulation.
  - Importance: high
  - Notes: Start here for multi-stream WAM training, optional 3D deployment inputs, action-only versus full-joint inference, and evidence for geometry/semantic auxiliary supervision. LIBERO-Plus results follow the v3 evaluation fix (88.6% vs π0.5 85.7%); the real-robot gain from joint generation over action-only is not statistically clear.

- [[Robot/WAM/LightWAM_论文总结|Light-WAM 论文总结]]
  - Topic: Light-WAM, efficient WAM, Wan2.1-T2V-1.3B, latent video co-training, LoRA, sparse WAM adapters, StateFusionActionExpert, learned-query pooling, action-only inference, and training/inference efficiency.
  - Importance: high
  - Notes: Start here for separating training-time future-video supervision from inference-time direct action decoding. Tables 3–4 show the speed-up comes mainly from the one-pass action head, latent caching, and downsampling rather than the smaller backbone; on the real robot it trails π0.5 on all three tasks.

- [[Robot/WAM/ZeroWAM_论文总结|Zero-WAM 论文总结]]
  - Topic: Zero-WAM, in-context human video task specification, HumanGen, task-diverse video-action pretraining, causal video-action modeling, MoT, in-context future chunk prediction, shortcut suppression, and zero-shot cross-task generalization.
  - Importance: high
  - Notes: Start here for human-video-conditioned task generalization and the distinction between task-level zero-shot and no-data claims. A text-only variant on the same pretraining already reaches 39.44%, so about three quarters of the gain over LingBot-VA appears without human video, and the video gain depends on IFP.

- [[Robot/WAM/WM-DAgger_论文阅读笔记|WM-DAgger 论文阅读笔记]]
  - Topic: WM-DAgger, DAgger, OOD recovery data, action-conditioned world model, EAC-WM, Action2Image, corrective action synthesis, consistency-guided filtering, and few-shot imitation learning.
  - Importance: high
  - Notes: Start here for using a world model as an offline DAgger data generator, especially the deviation/recovery construction and terminal-frame hallucination filtering. Ablations support the direction constraint and the filter, but do not show that the multi-frame world model beats single-frame generation (DMD).

- [[Robot/WAM/SuperMimic_论文阅读笔记|SuperMimic 论文阅读笔记]]
  - Topic: SuperMimic, humanoid whole-body control, motion tracking, differentiable world model, BPTT, short-horizon actor-critic, SONIC comparison, PPO-WM, Unitree G1, and velocity goal encoder.
  - Importance: high
  - Notes: Start here for model-based RL on humanoid motion tracking, especially why first-order gradients through a learned simulator surrogate beat PPO, the role of the critic, and the caveats of the 1000x GPU-hour claim.

- [[Robot/WAM/WAVE-0_论文阅读笔记|WAVE-0 论文阅读笔记]]
  - Topic: WAVE-0, latent world action model, π0.5, frozen SigLIP feature space, residual latent world model, counterfactual ranking loss, latent action plans, future-conditioning resampler, auxiliary world-model supervision, LIBERO-Plus/Pro, RoboTwin 2.0.
  - Importance: high
  - Notes: Start here for adding an action-grounded latent world model to a VLA. The π0.5+WM auxiliary-loss baseline already gives +9.13 on RoboTwin while inference-time future conditioning adds only ~2 points; includes code-verified gradient flow (undisclosed detach), resampler structure, and the full Q&A from our close reading.

- [[Robot/WAM/OpenWAM_论文阅读笔记|OpenWAM 论文阅读笔记]]
  - Topic: OpenWAM (arXiv 2609.07398, not the Stanford OpenWAM 2610.07922), OpenWAM-Infra C(E,S,M), composable world-action model, joint self-attention, visibility attention mask, joint flow matching, independent (t_v,t_a) noise plane, synchronized vs asynchronous denoising schedules, video-decode skip, DiT velocity cache, S-VAE, 80-D unified action space, OpenWAM-Study findings, OpenWAM-α (Wan2.2-TI2V-5B + 1B ActionDiT), egocentric + robot co-training, RoboTwin 2.0, LIBERO-Plus.
  - Importance: high
  - Notes: Start here for which video-generative WAM design choices have controlled evidence. Action-sees-future-video at training time is a robust ~5-point effect, but sync-vs-async denoising differences sit within single-run noise, and the deployed control path does not decode video. WAMs fit better in distribution while VLAs generalize better OOD (α trails top VLAs on LIBERO-Plus, C2R Randomized, RoboDojo Open). Includes code-verified 80-D/dexterous-slot details and the full close-reading Q&A.

## Physical Intelligence PI Series

- [[Pi_0机器人文章分析|pi0 机器人文章分析]]
  - Topic: pi0, openpi, PaliGemma, VLM backbone, flow matching action expert, prefix/suffix tokens, attention masks, KV cache.
  - Importance: high
  - Notes: Start here for pi0 architecture and openpi implementation questions.

- [[Pi_0.5综述|pi0.5 综述]]
  - Topic: pi0.5, long-horizon tasks, high-level language intermediate outputs, adaptive RMSNorm, timestep conditioning, flow matching action expert.
  - Importance: high
  - Notes: Use for pi0.5 architecture, training flow, and language/action decomposition.

- [[Pi_0.6论文问题解答|pi0.6 论文问题解答]]
  - Topic: pi0.6, Section V-A, continuous action chunks, intermediate text, FAST discrete action tokens, joint likelihood, Knowledge Insulation.
  - Importance: high
  - Notes: Use for pi0.6 model-specific questions.

- [[Pi_star0.6论文问题解答|pi*0.6 / RECAP 论文问题解答]]
  - Topic: pi*0.6, RECAP, experience corrections, value model, advantage-conditioned policy, positive/negative losses, offline RL pretraining.
  - Importance: high
  - Notes: Use for policy improvement, advantage conditioning, and correction-learning questions.

- [[Pi0_7_technical_report|π0.7 技术报告]]
  - Topic: π0.7, steerable generalist VLA, rich context conditioning, subtask instruction, subgoal images, episode metadata, MEM-style video history encoder, RTC, CFG, mixed-quality data, π*0.6 behavior distillation.
  - Importance: high
  - Notes: Use for π0.7 architecture, prompt/context steering, mixed-quality data handling, and links between π0.6, π*0.6/RECAP, MEM, and generalist robot foundation models.

## RT Series and Web-Scale VLA

- [[RT-1 论文综述|RT-1 论文综述]]
  - Topic: RT-1, Robotics Transformer, large-scale real-world robot behavior cloning, language-conditioned EfficientNet, TokenLearner, Transformer policy, discrete action bins, multi-task robot data scaling.
  - Importance: high
  - Notes: Start here for early large-scale robot transformer policies, RT-1 architecture, action discretization, and the data-scaling lineage leading to RT-2 and later VLA models.

- [[RT-2 论文综述|RT-2 论文综述]]
  - Topic: RT-2, Vision-Language-Action model, PaLI-X/PaLM-E co-fine-tuning, web knowledge transfer to robot control, VQA-style action prompting, action tokens, semantic generalization.
  - Importance: high
  - Notes: Use for RT-2's VLM-to-action-token formulation, semantic generalization, web-scale co-training, and comparisons with RT-1, FAST, OpenVLA/Octo, and pi-series VLA models.

## Action Tokenization

- [[FAST_知识总结|FAST 知识总结]]
  - Topic: FAST, action chunk tokenization, quantile normalization, DCT, sparse frequency-domain integer matrix, low-frequency-first flattening, BPE, FSQ.
  - Importance: high
  - Notes: Start here for action tokenization and FAST vs diffusion/VLA action output questions.

## Diffusion and Continuous-Action Policies

- [[Diffusion Policy 概述|Diffusion Policy 概述]]
  - Topic: Diffusion Policy, conditional diffusion model for action chunks, denoising future action sequences, multimodal behavior cloning, receding horizon control, CNN/Transformer policy variants.
  - Importance: high
  - Notes: Start here for diffusion-based robot policy learning, comparisons with BC/IBC/BET, and links between Diffusion Policy and later diffusion/flow action heads in robot foundation models.

- [[RDT-1B|RDT-1B]]
  - Topic: RDT-1B, diffusion foundation policy, DiT denoising, clean-action prediction, continuous action chunks, physically interpretable unified action space, multi-robot pretraining, bimanual manipulation, ACI cross-attention conditioning.
  - Importance: high
  - Notes: Start here for RDT-1B, diffusion-based robot foundation policies, continuous action modeling, unified action/proprioception representation, and comparisons with OpenVLA, Octo, ACT, and pi-series flow-matching policies.

## Humanoid and Generalist Robot Foundation Models

- [[GR00T N1 综述|GR00T N1 综述]]
  - Topic: GR00T N1, open foundation model for generalist humanoid robots, dual-system VLA architecture, Eagle-2 VLM System 2, DiT / flow-matching System 1, embodiment-specific state/action adapters, data pyramid with real data, simulation trajectories, and neural trajectories.
  - Importance: high
  - Notes: Start here for humanoid robot foundation models, GR00T N1 architecture, VLM-conditioned action diffusion/flow matching, multi-source data mixture, rapid embodiment adaptation, and comparisons with RDT-1B, π0.7, RT-2, and Diffusion Policy.

- [[Gemini Robotics 1.5 综述|Gemini Robotics 1.5 综述]]
  - Topic: Gemini Robotics 1.5, multi-embodiment VLA, embodied reasoning VLM, thinking VLA, tool use, success detection, safety reasoning, motion transfer, and closed-loop robot agent orchestration.
  - Importance: high
  - Notes: Use for next-generation robot agent systems where high-level embodied reasoning, planning, progress monitoring, and low-level VLA action execution are separated into cooperating modules.

- [[MolmoAct2论文框架分析|MolmoAct2 论文框架分析]]
  - Topic: MolmoAct2, open action reasoning model for real-world robot deployment, Molmo2-ER embodied reasoning backbone, FAST action tokenizer, flow-matching continuous action expert, per-layer KV conditioning, adaptive depth-token reasoning, and inference optimization.
  - Importance: high
  - Notes: Use for deployment-oriented VLA systems that connect embodied/spatial reasoning, action tokenization, continuous control, depth reasoning, and open robot data/recipe reproducibility.

- [[Robot/VLA/PEAR_论文阅读笔记|PEAR 论文阅读笔记]]
  - Topic: PEAR (arXiv 2611.18562, MIT HAN Lab), robot-use agent (RUA), robot-use RL (RURL), Qwen3.8-27B, simulation-only RL with a 0/1 episode reward, GRPO group advantage, DAPO group filter, score centering for asynchronous rollout, three-stage curriculum (LIBERO then RoboDojo), end-effector pose JSON protocol, LMCache / FSDP + sequence parallelism / gradient checkpointing, MTP speculative decoding, LIBERO-Plus/Pro vs π0.5, zero-shot real dual-arm YAM, full RoboDojo 5.50%.
  - Importance: high
  - Notes: Start here for training an open reasoning model to operate robots directly without a harness or demonstrations. LIBERO 1.6% → 74.4% and real-robot 18/30 are real, but the transfer evidence is narrow: full RoboDojo is only 5.50% (68.5% of episodes exhaust the 256k context), the real-robot tasks are the two trained families, and success is tied to long thinking and detailed prompts. Includes a 16-question close-reading Q&A (GRPO baseline, score centering derivation, 50k GPU-hour accounting, MTP, repo-only PEAR-Fast) and notes the Neso follow-up (arXiv 2612.02557).

## Robot Memory Models

- [[MEM 文章分析|MEM 文章分析]]
  - Topic: MEM, long-horizon robot memory, high-level language memory, low-level video memory, pi0.6-MEM, proprioceptive state, task adaptation.
  - Importance: high
  - Notes: Start here for memory-augmented VLA and long-horizon robotic manipulation questions.

## Robot Hardware and Imitation Learning

- [[ALOHA与ACT完整笔记|ALOHA 与 ACT：从低成本双臂数据采集到闭环稳定性]]
  - Topic: ALOHA, ACT, action chunking, CVAE, temporal ensemble, padding loss, delta-action loss, closed-loop stability, LIBERO evaluation.
  - Importance: high
  - Notes: 唯一主笔记；按“硬件与数据 → ACT 结构 → 训练目标 → 推理闭环 → 实验边界”阅读，实验日志仍保留在 BestPractice/。

- [[BestPractice/2026-07-16-LeRobot-ACT调试与ALOHA数据可视化|2026-07-16 LeRobot ACT 调试与 ALOHA 数据可视化]]
  - Topic: LeRobot 0.4.4, ACT training debug, ALOHA dataset cache, Rerun synchronized cameras, joint signals, nominal bimanual forward kinematics, and frame-by-frame visualization.
  - Importance: medium
  - Notes: Use as an implementation-oriented companion to the ALOHA/ACT paper note when reproducing training entry points, VS Code debugging, dataset inspection, and 3D episode visualization.

- [[BestPractice/2026-07-20-ACT-A-Sanity实验与模型源码调试|2026-07-20 ACT A-Sanity 实验与模型源码调试]]
  - Topic: ACT A-Sanity launcher, LIBERO offline and closed-loop evaluation design, LeRobot dataset statistics, Accelerate BF16, CVAE, attention, and positional encoding.
  - Importance: medium
  - Notes: Use for the experiment plan and source-level reasoning that preceded the formal A-Sanity training run.

- [[BestPractice/2026-07-23-ACT离线评测与标定可视化|2026-07-23 ACT 离线评测与标定可视化]]
  - Topic: ACT offline checkpoint comparison, LIBERO calibrated agentview, Panda IK visualization, GT/prediction command semantics, action metrics, and Rerun tables.
  - Importance: medium
  - Notes: Use for interpreting teacher-forced ACT results and the visualization-only LIBERO image-orientation correction.

- [[BestPractice/2026-07-24-ACT-A-Sanity收尾与后续实验指南|2026-07-24 ACT A-Sanity 收尾与后续实验指南]]
  - Topic: ACT A-Sanity measured results, LIBERO closed-loop success, action chunking baseline, delta-action loss, temporal ensemble, proprioception noise, and experiment design.
  - Importance: medium
  - Notes: Use for the completed five-demonstration A-Sanity evidence and the implementation plan for the 20-demonstration A0/A1/A2/A3 comparisons.

- [[BestPractice/2026-07-27-ACT末尾样本等权与VAE实验结论|2026-07-27 ACT 末尾样本等权与 VAE 实验结论]]
  - Topic: ACT observation-equal loss, terminal-horizon supervision, padding masks, CVAE, LIBERO closed-loop evaluation, action jerk, and gripper stability.
  - Importance: medium
  - Notes: Use for the controlled 20-demonstration result in which ObsEqual improved success from 15% to 45% and VAE reached 95%, together with the single-seed evidence limits.

- [[BestPractice/2026-07-27-PushT-BCChunk与Diffusion模型规划和训练|2026-07-27 PushT BCChunk 与 Diffusion 模型规划和训练]]
  - Topic: PushT, BCChunk, Diffusion Policy, action chunks, fixed data split, paired initialization, clean-action regression, and epsilon prediction.
  - Importance: medium
  - Notes: Use for the controlled BCChunk/Diffusion experiment design, shared model settings, Smoke training evidence, and the boundary between training loss and later closed-loop conclusions.

- [[BestPractice/2026-07-29-PushT-Benchmark阶段性结论|2026-07-29 PushT Benchmark 阶段性结论]]
  - Topic: PushT, BCChunk, Diffusion Policy, checkpoint selection, development closed-loop comparison, paired DDPM sampling, action-chunk diversity, and evidence limits.
  - Importance: medium
  - Notes: Use for the completed 200k training, selected BC-150k/DP-175k comparison, E1 paired sampling result, and the distinction between offline diversity and successful closed-loop multimodality.

- [[BestPractice/2026-07-30-PushT-E5原型条件实验实现|2026-07-30 PushT E5 原型条件实验阶段性成果]]
  - Topic: PushT, prototype-conditioned BCChunk and Diffusion Policy, held-out audit, requested-achieved confusion matrix, adherence, fixed DDPM noise, and controllability limits.
  - Importance: medium
  - Notes: Use for the completed E5 checkpoint selection and formal evidence that prototype embeddings affect actions without establishing reliable semantic mode control.

- [[BestPractice/2026-07-31-PushT路线条件与SmolVLA-LIBERO训练基建|2026-07-31 PushT 路线条件与 SmolVLA LIBERO 训练基建]]
  - Topic: PushT RF7 route fields, route-conditioned BCChunk and Diffusion Policy, SmolVLA LIBERO offline loading, B0 training, Rerun, and multi-GPU experiment infrastructure.
  - Importance: medium
  - Notes: Use for the transition from E5 prototype IDs to RF7 spatial route conditions and the completed SmolVLA B0 offline training infrastructure, while distinguishing launch readiness from formal model results.

## Useful Cross-Topic Notes

- [[VQVAE_综述|VQ-VAE 综述]]
  - Topic: discrete token modeling, codebook, autoregressive prior.
  - Importance: high
  - Notes: Useful when comparing image/action tokenization with VLA action token design.

- [[PPO_逻辑重构版|PPO]]
  - Topic: PPO, advantage, actor-critic, policy gradient.
  - Importance: high
  - Notes: Useful for understanding why pi*0.6/RECAP discusses alternatives to PPO/TRPO.

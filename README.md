# Grid-AI Co-Scheduling Simulator (`sim_core`) & Safe Reinforcement Learning Brain (`HetMCKP-SafeRL`)

本仓库包含面向**混合负载 GPU 集群（在线推理 + 离线推理 + 分布式训练）与三相不平衡配电网（IEEE 13 / 34-Bus OpenDSS）协同调度**的：
1. **纯物理闭环仿真底座（`sim_core/`）**：严格决策-物理分离、128 卡唯一资源所有权、三子引擎零通信、两阶段栏栅同步、全过程 `[0, T_complete]` 统一 21 项评测基准（7/7 项单元测试全通过）。
2. **第 5 层可插拔安全强化学习算法（`het_mckp/`）**：**`HetMCKP-SafeRL`**（Set-Transformer + 方案 A 双在线输出头 + 状态解耦自监督 `PowerNet` + 隐函数定理精确梯度可微异构多选背包 Het-MCKP + 神经网络滞回惯性 + 5 代价拉格朗日 RLPD 训练框架）及冻结最优权重 [checkpoints/het_mckp_best.pt](checkpoints/het_mckp_best.pt)。
3. **对比基线与实测结果（`experiments/` & `docs/`）**：无调度基线（`ComputeFirst`）、`OpenG2G-OFO`（原始-对偶在线反馈批大小调控）与 `HetMCKP-SafeRL` 在未见 7 天盲测周（`Week_Blind_v6_Normal`, IEEE 34-auto）上的完整三方对照。
4. **完整数据溯源与处理文档（[DATA_PROVENANCE.md](DATA_PROVENANCE.md)）**：全部 7 类真实公开数据集的官方原始链接、DOI、SHA-256 校验与逐项筛选/预处理流程。

---

## 目录结构

```text
Simulate/
├── README.md                              # 项目总览、架构规范、算法原理与最终 21 项实验结果
├── DATA_PROVENANCE.md                     # 全部 7 类公开数据集的原始下载链接、DOI 与预处理说明
├── sim_core/                              # 纯物理三引擎仿真底座与统一评测基准
│   ├── task.py                            # 统一 WorkloadTask / TaskView / TaskCommand / EnergyBill
│   ├── pool.py                            # 128 卡 (32×4) 唯一物理卡池 SharedPool（仅总控持有）
│   ├── online_engine.py                   # 在线推理子引擎（模型级 Batch + 副本扩缩容）
│   ├── offline_engine.py                  # 离线推理子引擎（逐作业启停 + 4 档 Batch）
│   ├── training_engine.py                 # 分布式训练子引擎（整机 Gang + 60s saving/resuming）
│   ├── environment.py                     # 第 4 层傻瓜按序总控 UnifiedSimEnv + UnifiedPowerMeter + OpenDSS
│   ├── brain.py                           # 统一 Brain 插件接口 + ComputeFirstBrain + GridAwareHeuristicBrain
│   ├── benchmark.py                       # 全过程 [0, T_complete] 21 项指标评测器（同大脑持续运行至全量完工）
│   └── verify_sim_core.py                 # 7 项纯物理底座单元测试（全通过）
├── het_mckp/                              # 第 5 层 HetMCKP-SafeRL 安全强化学习大脑
│   ├── mckp_layer.py                      # 熵正则可微异构多选背包 + 精确解析 IFT 反向传播 + float64 梯度校验
│   ├── model.py                           # Set-Transformer + 方案 A 双在线头 + 自监督 PowerNet + Twin Critics
│   ├── het_mckp_brain.py                  # 纯原始观测编码 + 大脑自记忆 + 神经滞回 + 差分指令编译器
│   ├── train_het_mckp.py                  # 严格历史周离线到在线 RLPD + 5 代价拉格朗日 SafeRL 训练器
│   ├── eval_7day_sametail.py              # 三方零样本盲测复现脚本（ComputeFirst / OpenG2G-OFO / HetMCKP-SafeRL）
│   └── plot_7day_final.py                 # 2×3 合并电压区间三方对比出图脚本
├── experiments/
│   ├── run_openg2g_7day.py                # OpenG2G-OFO 批大小调控基线实现
│   └── results/summary_3way.json          # 最终验证的 21 项三方盲测原始 JSON
├── checkpoints/
│   └── het_mckp_best.pt                   # 冻结最优权重（严格仅用历史周训练与挑选，2.0 MB）
└── docs/
    ├── 01_sim_core_architecture.html      # 五层纯物理底座交互式架构图
    ├── 02_het_mckp_brain.html             # 第 5 层 HetMCKP-SafeRL 神经网络结构图
    ├── 03_7day_blind_results.md           # 最终 21 项指标三方对比报告
    └── figures/
        └── het_mckp_7day_normal_34auto.png # 全过程功率与馈线电压区间三方对比图
```

---

## 1. 五层纯物理底座（`sim_core`）与极简原始观测

交互式架构图：[docs/01_sim_core_architecture.html](docs/01_sim_core_architecture.html)

1. **大脑完全插件化，底座傻瓜按序执行**：任何大脑（RL、Agent、OpenG2G、启发式）只读不可变的纯原始 `SimObservation`（**零模式标签、零雅可比探针、零查表功耗先验、零驻留冷却提示、零 `rejected_cmds` 违规回执**），唯一出口是有序 `list[TaskCommand]`。总控严格按来单顺序执行，不自动排序、不暗中抢卡，非法或空卡不足指令静默跳过。
2. **三子引擎零通信 + 两阶段栏栅同步**：128 卡 `SharedPool` 仅由 `UnifiedSimEnv` 持有；步中三引擎各自闭门事件驱动推进，步末栏栅一次性统一还卡并做零撞卡校验，引擎推进顺序比特级无关（最大误差 `0.0`）。
3. **统一原始输入 $s_t$**：
   - 全局状态 $\mathbf{g}_t = (t_{\text{now}}, P_t^{\text{pod}}, V_t^{\min}, V_t^{\max}, P_t^{\text{cap}}, \mathcal{C}_t^{\text{dr}}, \mathcal{F}_t^{\text{gpu}})$
   - 在场可见任务 $\mathbf{x}_{i,t} = (\kappa_i, \rho_i, t_i^{\text{arr}}, n_i^{\text{req}}, g_i^{\text{req}}, \sigma_{i,t}, \mathcal{G}_{i,t}, b_{i,t}, r_{i,t})$
   - 3 个在线服务网关实时监控 $\mathbf{q}_{k,t}^{\text{on}}$（严格因果，仅统计 `arrival <= now_s`）

---

## 2. 第 5 层安全强化学习算法（`HetMCKP-SafeRL`）

交互式网络结构图：[docs/02_het_mckp_brain.html](docs/02_het_mckp_brain.html)

1. **全异构统一动作空间**：
   - **Set-Transformer 骨干 + 大脑内部 8 拍电网记忆**：仅从原始观测自维护历史窗口、请求到达率 EMA 与任务已运行时长。
   - **在线服务方案 A 双输出头**：旁路输出头 ① 选模型级 `batch ∈ {8, 32, 64, 128}`；副本头 ② 在以神经锚点（含当前副本数选项）生成的 5 档副本数中打分并送入背包。
   - **离线推理头**：逐作业输出 `[停, b=8, b=32, b=64, b=128]` 五档打分。
   - **分布式训练头**：逐作业输出 `[停, 跑]` 二档打分（其余 3 档掩码 $-\infty$）。
2. **状态解耦自监督 `PowerNet` + 精确 IFT 可微异构多选背包（Het-MCKP）**：
   - `PowerNet` 仅由真实电表功率 $P_{t}^{\text{pod}}$ 自监督学习底座静耗、训练/离线/在线各档功率及过渡态单卡功耗，零底座查表；
   - 在 128 GPU 容量与神经功率预算 $P_t^{\text{budget}}$（叠加 `active_cap_kw` 与 90s 预告 DR 物理上界）双重约束下求解熵正则严格凸异构多选背包，并通过**隐函数定理（IFT）**精确反传解析梯度（float64 数值检验相对误差 `1.17e-9` / `5.20e-9`）；
   - 通过耦合进 IFT 的可学习滞回偏置（`stay_bonus_tr`、`stay_bonus_on`、`hyst_kw`）与同级别非抢占打包规则消除锯齿抖动。
3. **5 代价拉格朗日 RLPD 训练**：
   - 联合优化纯物理主奖励 $R_t$ 与 5 项安全/服务约束代价（电网电压/DR 越限、在线延迟、训练滞留、离线超时预警、切换抖动代价），采用双 Q Twin Critics、自动对偶乘子更新及 50/50 演示-在线 RLPD 采样，**严格仅在历史周（`dev`、`ood_a`、`main`、`dev_13_auto_sgl`）上训练与挑选权重**。

---

## 3. 7 天未见盲测三方最终对比结果（`Week_Blind_v6_Normal` · IEEE 34-auto）

> 统一口径：投放 7 天内到达的全部任务（在线推理 27,303,999 条请求、高优训练 3 个、普通训练 123 个、离线推理 20 个），各算法持续按自身策略运行至全部任务 100% 完工；全部 21 项指标在完整时间线 `[0, T_complete]` 上统一计算。训练与离线时延均为**附加时延**（总耗时减自身理想计算时长）。完整报告见 [docs/03_7day_blind_results.md](docs/03_7day_blind_results.md)，原始数据见 [experiments/results/summary_3way.json](experiments/results/summary_3way.json)。

![全过程功率与馈线电压区间三方对比：ComputeFirst vs OpenG2G-OFO vs HetMCKP-SafeRL](docs/figures/het_mckp_7day_normal_34auto.png)

| 指标类别 | 指标名称 | ComputeFirst（无调度） | OpenG2G-OFO | **HetMCKP-SafeRL（我们的方法）** | 相对无调度变化 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **电网安全** | 欠压积分 `U` (`pu·s`) | 1164.8 | 1164.8 | **125.5** | **-89.2%** |
| 电网安全 | 欠压总时长 `UV` (`h`) | 30.74 | 30.74 | **11.72** | **-61.9%** |
| 电网安全 | 过压积分 `O` (`pu·s`) | 43.3 | 43.3 | **13.5** | **-68.9%** |
| 电网安全 | 过压总时长 `OV` (`h`) | 0.65 | 0.64 | **0.17** | **-73.8%** |
| 电网安全 | DR 超额电量 (`kWh`) | **0.000** | **0.000** | **0.000** | 持平 |
| **在线推理** | `TTFT <= 2 s` 达标率 (`%`) | **99.988%** | 99.987% | 99.876% | -0.112% |
| 在线推理 | P99 首字延迟 TTFT (`ms`) | **909.4** | **909.4** | 1171.9 | +262.5 ms |
| 在线推理 | P99 端到端推理完成时延 (`s`) | **11.77** | **11.77** | 14.66 | +2.89 s |
| **高优训练** | 算术平均附加时延 (`min`) | 1.80 | 1.80 | **0.63** | **-65.0%** |
| 高优训练 | P99 附加时延 (`min`) | 4.78 | 4.78 | **1.35** | **-71.8%** |
| 高优训练 | 达标率 · 附加时延 `<= 2 h` (`%`) | **100.0%** | **100.0%** | **100.0%** | 持平 |
| **普通训练** | 算术平均附加时延 (`h`) | **0.58** | **0.58** | 4.71 | +4.13 h |
| 普通训练 | P99 附加时延 (`h`) | **2.67** | **2.67** | 11.99 | +9.32 h |
| 普通训练 | 达标率 · 附加时延 `<= 24 h` (`%`) | **100.0%** | **100.0%** | **100.0%** | 持平 |
| **离线推理** | 算术平均附加时延 (`min`) | **0.24** | 0.25 | **0.24** | **持平** |
| 离线推理 | P99 附加时延 (`min`) | **0.47** | 1.26 | **0.47** | **持平** |
| 离线推理 | 达标率 · 附加时延 `<= 1 h` (`%`) | **100.0%** | **100.0%** | **100.0%** | 持平 |
| **稳定性与开销** | 状态切换损耗电量 (`kWh`) | **4.5** | **4.5** | 6.3 | +1.8 kWh |
| 稳定性与开销 | 训练暂停次数 | **32** | **32** | **32** | **持平** |
| 稳定性与开销 | 在线冷启动次数 | **698** | 699 | 837 | +139 |
| 稳定性与开销 | 单步决策耗时 (`ms`) | **0.01** | 0.05 | 6.49 | `< 0.025%` 步长 |

---

## 4. 数据集原始链接与预处理速览

完整下载地址、SHA-256、过滤规则与预处理细节请参阅 **[DATA_PROVENANCE.md](DATA_PROVENANCE.md)**：

- **在线到达（Azure LLM Inference Trace, 2024）**：<https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv>（0 删除，2,730 万条全部保留，固定哈希 60%/25%/15% 路由）
- **在线与离线推理实测功率（ML.ENERGY Benchmark v3.0）**：<https://huggingface.co/datasets/ml-energy/benchmark-v3>（revision `f4db020a045a92cc212199f889e57d55f9fa6391`）
- **在线 Prefill 标定（Splitwise H100 TP4）**：<https://raw.githubusercontent.com/Mutinifni/splitwise-sim/8f99e7dc9b407f4ce2488d03dd44c0b8b946dab0/data/perf_model.csv>
- **训练作业到达（NLR Kestrel H100 Slurm）**：<https://doi.org/10.7799/3023270>（筛 `gpu-h100`、`COMPLETED`、整机 `{2,4,8,16}` 节点）
- **训练整机功率波形（NLR Generative AI Power Profiles）**：<https://doi.org/10.7799/3025227> / <https://github.com/vellankisathwik/Generative-AI-Workload-Power-Profiles>（41 条 0.2 s H100 实测波形，同节点确定性绑定）
- **离线作业到达（AcmeTrace `trace_seren.csv`）**：<https://github.com/InternLM/AcmeTrace> / <https://huggingface.co/datasets/Qinghao/AcmeTrace>（筛 `Eval`、`COMPLETED`、1 节点 4 卡，哈希绑定 3 个 GPQA 模型）
- **电网背景负荷（U.S. EIA Open Data API v2, `ISNE`）**：<https://api.eia.gov/v2/electricity/rto/region-data/data/>（前 28 天峰值归一化）
- **配电网模型（OpenDSS IEEE 13 / 34-Bus）**：[IEEE-13](https://github.com/dss-extensions/electricdss-tst/blob/master/Version8/Distrib/IEEETestCases/13Bus/IEEE13Nodeckt.dss) · [IEEE-34](https://svn.code.sf.net/p/electricdss/code/!svn/bc/4176/trunk/Version8/Distrib/IEEETestCases/34Bus/ieee34Mod1.dss)

---

## 5. 快速复现命令

```bash
# 1. 运行纯物理仿真底座 7 项单元测试
python sim_core/verify_sim_core.py

# 2. 使用冻结权重复现 7 天盲测三方完整 21 项对比（ComputeFirst / OpenG2G-OFO / HetMCKP-SafeRL）
python het_mckp/eval_7day_sametail.py

# 3. 生成 2×3 合并电压区间对比图
python het_mckp/plot_7day_final.py

# 4. 从零开始仅在历史周上重新训练 HetMCKP-SafeRL
python het_mckp/train_het_mckp.py --mode train_eval --epochs 6 --updates 150 --workers 4 --seed 42
```

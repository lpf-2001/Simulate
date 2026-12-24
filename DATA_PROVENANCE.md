# 数据集原始来源、下载链接与完整预处理规范（Data Provenance & Preprocessing）

本文档记录本仓库仿真平台所使用的**全部 7 类真实公开数据集**的官方原始链接、版本号 / DOI、校验指纹（SHA-256）、授权协议、原始字段以及逐项透明的筛选与预处理流程。

> **核心透明声明**：三套原始任务到达轨迹（Azure、Kestrel、AcmeTrace）**本身均不公开模型名称**，因此不存在“因为某个模型缺少实测功率曲线而删减任务记录”的情况；每类工作负载仅做了与 128 卡 H100 物理集群口径一致的硬件与任务状态对齐，并 100% 确定性绑定到对应的 H100 实测功率/吞吐曲线。

---

## 一、原始数据集总览与官方下载链接

| 类别 | 数据集名称 | 官方原始链接 / DOI | 锁定版本 / SHA-256 | 许可证 / 引用 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 在线推理到达轨迹** | Azure LLM Inference Trace (May 2024, Conversation & Code, 1 week) | 说明页：<https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md><br>Conversation 下载：<https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv><br>Code 下载：<https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv> | Conv: `a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941` (`27,303,999` 行)<br>Code: `71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f` (`16,803,695` 行) | CC BY 4.0（Stojkovic et al., *DynamoLLM*, HPCA 2025, <https://arxiv.org/abs/2408.00741>） |
| **2. 在线与离线推理 H100 功率/吞吐曲线** | ML.ENERGY Benchmark v3.0 (`lm-arena-chat` & `gpqa`) | HuggingFace 数据集：<https://huggingface.co/datasets/ml-energy/benchmark-v3><br>官网与字段定义：<https://ml.energy/> / <https://ml.energy/data/api/records/> | Git revision: `f4db020a045a92cc212199f889e57d55f9fa6391` | ML.ENERGY Benchmark v3.0（Chung et al., <https://ml.energy/>） |
| **3. 在线 Prefill 计时标定** | Splitwise H100 TP4 性能标定表 | 原始 CSV：<https://raw.githubusercontent.com/Mutinifni/splitwise-sim/8f99e7dc9b407f4ce2488d03dd44c0b8b946dab0/data/perf_model.csv><br>建模代码：<https://github.com/Mutinifni/splitwise-sim/blob/8f99e7dc9b407f4ce2488d03dd44c0b8b946dab0/performance_model.py> | Source SHA-256: `dbbe505d1d64fc4bd1ec03c50edf944643586de4f68a81e94cbd55dd5bdfbf41` | Patel et al., *Splitwise*, ISCA 2024 |
| **4. 分布式训练到达轨迹** | NLR (原 NREL) Kestrel HPC Slurm Jobs Data | DOI：<https://doi.org/10.7799/3023270><br>DOE OSTI 数据目录：<https://www.osti.gov/biblio/3023270> | OSTI ID: `3023270`（2025 年 1–11 月 `gpu-h100` 整节点作业子集 `4,594` 条） | NLR / DOE Open Data |
| **5. 分布式训练 H100 整机功率波形** | NLR Generative AI Workload Power Profiles | DOI：<https://doi.org/10.7799/3025227><br>GitHub 镜像：<https://github.com/vellankisathwik/Generative-AI-Workload-Power-Profiles> | Git revision: `a2571b6a6a5d9bb89c4e8fd62ed273c28be811e9`（41 条 0.2 s 实测训练波形，`metadata.csv` SHA-256 `385f2051...`） | NLR / DOE Open Data |
| **6. 离线推理到达轨迹** | AcmeTrace (`trace_seren.csv`, `trace_kalos.csv`) | GitHub：<https://github.com/InternLM/AcmeTrace><br>HuggingFace：<https://huggingface.co/datasets/Qinghao/AcmeTrace> | `trace_seren.csv` 共 `818,327` 条原始作业记录 | Hu et al., *Characterization of LLM Development in the Datacenter*, USENIX NSDI 2024 |
| **7. 电网背景负荷与配电网模型** | ① U.S. EIA Open Data API v2（ISO New England `ISNE` 逐时总负荷）<br>② OpenDSS IEEE 13 / 34 节点三相不平衡配电网 | EIA API：<https://api.eia.gov/v2/electricity/rto/region-data/data/><br>IEEE 13-Bus：<https://github.com/dss-extensions/electricdss-tst/blob/master/Version8/Distrib/IEEETestCases/13Bus/IEEE13Nodeckt.dss><br>IEEE 34-Bus：<https://svn.code.sf.net/p/electricdss/code/!svn/bc/4176/trunk/Version8/Distrib/IEEETestCases/34Bus/ieee34Mod1.dss> | IEEE13 SHA-256: `033ccd40...`<br>IEEE34 rev `4176` SHA-256: `f56f4045...` | U.S. EIA Public Domain；IEEE PES Distribution Test Feeders / OpenDSS（Kersting 1991; Dugan & McDermott 2011） |

---

## 二、逐类数据集详细处理流程

### 1. 在线推理（Azure Trace + ML.ENERGY `lm-arena-chat` + Splitwise）
1. **原始文件与字段**：`AzureLLMInferenceTrace_conv_1week.csv` 仅含 3 列 `TIMESTAMP, ContextTokens, GeneratedTokens`，**不含模型名**；官方 CSV 未做任何删改（**0 条删除**，全部 `27,303,999` 条请求 100% 保留），转换为内存映射二进制文件加快回放。
2. **确定性多模型路由**：因原始数据未公布模型名，采用无状态的确定性哈希 `SplitMix64(source_row_id + 20261207)` 将 53-bit 均匀随机数按固定阈值 `0.60 / 0.85` 分配至 3 个服务模型，进入 3 条严格隔离的 FIFO 队列（不串台）：
   - `60%` → `meta-llama/Llama-3.1-8B-Instruct`（`llama8b`，单副本 1×H100）
   - `25%` → `Qwen/Qwen3-32B`（`qwen32b`，单副本 2×H100，TP=2）
   - `15%` → `meta-llama/Llama-3.1-70B-Instruct`（`llama70b`，单副本 4×H100，TP=4）
3. **功率与吞吐绑定**：3 个模型分别绑定至 `ML.ENERGY Benchmark v3.0` (`lm-arena-chat`, H100 BF16) 在并发上限 `max_num_seqs ∈ {8, 32, 64, 128}` 下的实测逐秒 GPU 功率与单请求解码吞吐曲线（100% 对应，零缺失）。
4. **Prefill 标定**：从 `Splitwise` H100 TP4 (`batch_size = 1`, Llama-2-70B) 的 `prompt_time` 实测中位数做过原点线性拟合得到基准 prefill 速率，并按参数量与并行度显式缩放至 8B / 32B / 70B（`online_prefill_calibration.json` 明确记录为跨模型代理假设）。
5. **物理过渡开销**：模型冷启动耗时 `15 / 30 / 60 s`（8B / 32B / 70B）、同卡热恢复 `5 s`，过渡期按 `150 W/GPU` 计入 GPU 过渡能耗；副本缩容若空闲则 0 s 瞬时释放，若在忙则转入 `draining` 排空至最后一条请求完工后在步末栏栅释放。

### 2. 分布式训练（Kestrel Slurm 日志 + NLR H100 功率波形库）
1. **原始文件与字段**：Kestrel Slurm 作业日志提取字段 `id, partition, qos, state_simple, submit_time, nodes_req, gpus_requested`，**不公开模型名**（`source_model_identity = "not_published"`）。
2. **硬件与有效性过滤**（对齐 32 节点 × 4 卡 H100 集群与 NLR 实测波形节点档位）：
   - `partition == "gpu-h100"`
   - `state_simple == "COMPLETED"`
   - 整节点满卡请求：`gpus_requested == 4 * nodes_req`
   - 节点规模：`nodes_req ∈ {2, 4, 8, 16}`（即 8 / 16 / 32 / 64 卡；因为 NLR 官方公布的 41 条 H100 整机训练功率波形覆盖的正是 `{2, 4, 8, 16}` 节点）
   - 保留 Kestrel 原始 `qos`（`high` 高优先级 vs `normal` 普通优先级）与真实提交时间戳 `submit_time`。
3. **实测波形确定性绑定**：按时间顺序处理每个周窗口内的训练作业，若 `job_id` 在 NLR 目录中存在且节点数一致则直接绑定；否则在**相同节点数**的 NLR 实测波形（`llama2_70b_lora` 与 `stable_diffusion`，0.2 s 采样）中按“全表复用次数最少、平局按 `trace_id` 升序”确定性绑定，并预先计算精确前缀和焦耳积分。
4. **物理过渡开销**：训练为整机（4 卡）Gang 调度，不可调 batch；暂停进入 `60 s` 存盘 `saving`（期间继续占用整机，功耗 `600 W/node`），恢复进入 `60 s` 加载 `resuming`（`600 W/node`）。

### 3. 离线批量推理（AcmeTrace `trace_seren.csv` + ML.ENERGY GPQA）
1. **原始文件与字段**：`trace_seren.csv` 共 `818,327` 条记录，字段为 `job_id, user, node_num, gpu_num, cpu_num, type, state, submit_time, start_time, end_time, duration, queue, gpu_time`，**不公开模型名**（`source_model_identity = "not_published"`）。
2. **任务类型与硬件过滤**：
   - `type == "Eval"`（离线评测/推理作业）
   - `state == "COMPLETED"`
   - `node_num == 1`、`gpu_num == 4`、`duration > 0`（灵敏度测试周放宽至 `gpu_num <= 4`）
3. **模型与四档 Batch 功率曲线绑定**：对保留下的每条作业按 `SHA256(cluster + "/" + job_id) mod 3` 确定性分配至 3 个 `ML.ENERGY` GPQA H100 实测模型（`Qwen/Qwen3-8B`、`Qwen/Qwen3-14B`、`Qwen/Qwen3-32B`），固定输出 token 总工作量来自对应 GPQA 模板，并在 `batch ∈ {8, 32, 64, 128}` 四个档位上 100% 绑定实测功率与吞吐曲线。
4. **物理过渡开销**：`pause` 0 s 瞬时释放 GPU；切换 Batch 或 `resume` 耗时 `2 s`（`75 W/GPU`）；驻留冷却 `60 s` 以 `last_command_s` 计时。

### 4. 电网背景负荷、统一电表与 OpenDSS 潮流
1. **背景负荷归一化**：通过 EIA v2 API 拉取 `ISNE` 区域目标周 168 小时 + 此前 28 天（672 小时）共 840 小时逐时真实电网需求，用**前 28 天峰值**做归一化得到相对负荷形状 `demand_mw / prior_28d_peak_mw`，按 `background_gain` 缩放馈线基准有功/无功负荷。
2. **全过程连续运行时的昼夜循环**：当投放 7 天到达任务后、部分任务仍在第 7 天之后由各自大脑按自身策略继续跑完时，电网背景按 `hour = int(t_s // 3600) % 168` 自然从周日 `23:00` 衔接至周一 `00:00` 夜间低谷，避免卡死在单小时峰值。
3. **无重复计数统一电表（`UnifiedPowerMeter`）**：将 NLR 整机域（CPU+GPU，另补 `100 W/node` 辅助硬件）与推理纯 GPU 域（另补未覆盖节点 `200 W/node` 主机静态 + `50 W/GPU` 空闲卡功耗）互斥合账，乘以 `PUE = 1.2`、功率因数 `PF = 0.95` 得到唯一机房总功率 $P^{\text{pod}}$ 与无功 $Q^{\text{pod}}$，在 `aggregate` 模式下乘以聚合倍率（IEEE-13 为 16，IEEE-34 为 6）后送入 OpenDSS 做三相不平衡交流潮流求解（`auto` 模式下由外部 60 s 延迟调压分接头控制器调节，安全电压带 `[0.95, 1.05] pu`）。
4. **严格训练 / 双盲周隔离**：历史训练与选模仅使用 `dev`、`ood_a`、`main`、`dev_13_auto_sgl`；零样本盲测周 `Week_Blind_v6_Normal`（及 `Week_Blind_v6_Stress`、`Aux_High_20250721`）由事前冻结 SHA-256 清单生成，训练与选模阶段绝对不可见。

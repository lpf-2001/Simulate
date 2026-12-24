# 7 天未见盲测三方对比结果（Week_Blind_v6_Normal · IEEE 34-auto）

> [!IMPORTANT]
> **最终钉死评测口径**：
> - **统一全过程统计**：投放 7 天内到达的全部任务（在线推理 27,303,999 条请求、高优训练 3 个、普通训练 123 个、离线推理 20 个），各调度算法按自身策略持续运行直至全部任务 100% 完成；全部 21 项指标在完整运行时间线 `[0, T_complete]` 上统一计算。
> - **附加时延与达标率**：训练与离线推理的附加时延为任务实际总耗时扣除自身理想计算时长后的额外等待与切换耗时；达标阈值分别为在线推理 `TTFT <= 2 s`、高优训练 `<= 2 h`、普通训练 `<= 24 h`、离线推理 `<= 1 h`。
> - **原始数据**：[summary_3way.json](../experiments/results/summary_3way.json)。

---

## 一、全过程机房功率与馈线电压区间三方对比

![全过程功率与馈线电压区间三方对比：ComputeFirst vs OpenG2G-OFO vs HetMCKP-SafeRL](figures/het_mckp_7day_normal_34auto.png)

---

## 二、21 项最终指标三方对比总表

> 注：每行最优值以 **<span style="color:#059669">绿色加粗</span>** 标出（并列最优同时标出）。

| 指标类别 | 指标名称 | ComputeFirst（无调度） | OpenG2G-OFO | **HetMCKP-SafeRL（我们的方法）** | 相对无调度变化 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **电网安全** | 欠压积分 `U` (`pu·s`) | 1164.8 | 1164.8 | **<span style="color:#059669">125.5</span>** | **<span style="color:#059669">-89.2%</span>** |
| 电网安全 | 欠压总时长 `UV` (`h`) | 30.74 | 30.74 | **<span style="color:#059669">11.72</span>** | **<span style="color:#059669">-61.9%</span>** |
| 电网安全 | 过压积分 `O` (`pu·s`) | 43.3 | 43.3 | **<span style="color:#059669">13.5</span>** | **<span style="color:#059669">-68.9%</span>** |
| 电网安全 | 过压总时长 `OV` (`h`) | 0.65 | 0.64 | **<span style="color:#059669">0.17</span>** | **<span style="color:#059669">-73.8%</span>** |
| 电网安全 | DR 超额电量 (`kWh`) | **<span style="color:#059669">0.000</span>** | **<span style="color:#059669">0.000</span>** | **<span style="color:#059669">0.000</span>** | 持平 |
| **在线推理** | `TTFT <= 2 s` 达标率 (`%`) | **<span style="color:#059669">99.988%</span>** | 99.987% | 99.876% | -0.112% |
| 在线推理 | P99 首字延迟 TTFT (`ms`) | **<span style="color:#059669">909.4</span>** | **<span style="color:#059669">909.4</span>** | 1171.9 | +262.5 ms |
| 在线推理 | P99 端到端推理完成时延 (`s`) | **<span style="color:#059669">11.77</span>** | **<span style="color:#059669">11.77</span>** | 14.66 | +2.89 s |
| **高优训练** | 算术平均附加时延 (`min`) | 1.80 | 1.80 | **<span style="color:#059669">0.63</span>** | **<span style="color:#059669">-65.0%</span>** |
| 高优训练 | P99 附加时延 (`min`) | 4.78 | 4.78 | **<span style="color:#059669">1.35</span>** | **<span style="color:#059669">-71.8%</span>** |
| 高优训练 | 达标率 · 附加时延 `<= 2 h` (`%`) | **<span style="color:#059669">100.0%</span>** | **<span style="color:#059669">100.0%</span>** | **<span style="color:#059669">100.0%</span>** | 持平 |
| **普通训练** | 算术平均附加时延 (`h`) | **<span style="color:#059669">0.58</span>** | **<span style="color:#059669">0.58</span>** | 4.71 | +4.13 h |
| 普通训练 | P99 附加时延 (`h`) | **<span style="color:#059669">2.67</span>** | **<span style="color:#059669">2.67</span>** | 11.99 | +9.32 h |
| 普通训练 | 达标率 · 附加时延 `<= 24 h` (`%`) | **<span style="color:#059669">100.0%</span>** | **<span style="color:#059669">100.0%</span>** | **<span style="color:#059669">100.0%</span>** | 持平 |
| **离线推理** | 算术平均附加时延 (`min`) | **<span style="color:#059669">0.24</span>** | 0.25 | **<span style="color:#059669">0.24</span>** | **<span style="color:#059669">持平</span>** |
| 离线推理 | P99 附加时延 (`min`) | **<span style="color:#059669">0.47</span>** | 1.26 | **<span style="color:#059669">0.47</span>** | **<span style="color:#059669">持平</span>** |
| 离线推理 | 达标率 · 附加时延 `<= 1 h` (`%`) | **<span style="color:#059669">100.0%</span>** | **<span style="color:#059669">100.0%</span>** | **<span style="color:#059669">100.0%</span>** | 持平 |
| **稳定性与开销** | 状态切换损耗电量 (`kWh`) | **<span style="color:#059669">4.5</span>** | **<span style="color:#059669">4.5</span>** | 6.3 | +1.8 kWh |
| 稳定性与开销 | 训练暂停次数 | **<span style="color:#059669">32</span>** | **<span style="color:#059669">32</span>** | **<span style="color:#059669">32</span>** | **<span style="color:#059669">持平</span>** |
| 稳定性与开销 | 在线冷启动次数 | **<span style="color:#059669">698</span>** | 699 | 837 | +139 |
| 稳定性与开销 | 单步决策耗时 (`ms`) | **<span style="color:#059669">0.01</span>** | 0.05 | 6.49 | `< 0.025%` 步长 |

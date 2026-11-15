# IBS–OPES / CIBS–OPES：从采样失败诊断走向条件增强采样的自由能引擎

> **研究与工程设计稿 v2.0 · 2026-11-13**  
> **状态：研究设计，非已证实的新方法**  
> **主要载体：OpenMM + 已有原生 GPU CV/bias kit + IBS/AIBS 生成势 + augmented MBAR**  
> **建议工作名：CIBS–OPES（Conditional Integrated Boltzmann Sampling with OPES）**；正式命名须在系统性文献检索及实验验证后确定。

---

## 0. 一页决策摘要

**我们不是再造一个 OPES，也不是宣称 IBS + OPES 相加就有创新。** 现有 AIBS 论文已经给出两个彼此独立的采样问题：

1. **Alchemical-state support failure**：IBS 在线偏移量与慢变构象相互反馈，部分 λ 窗口一端失去统计支持。AIBS 的冻结分段和相反 tilts 对此有效。
2. **Configurational trapping**：即使全部 λ 态均有支持，蛋白–配体–水的构象盆地仍可能不交换。这需要 OPES 等构象增强采样，但偏置一个“相关标记”不一定解除真正的慢势垒。

这两个问题的工程和统计解法不同。因此拟开发三层系统：

- **V1 / IBS–OPES**：固定的 AIBS/IBS 混合 Hamiltonian + 单个共享 OPES 构象偏置；先学习、后冻结、再生产；使用真实生成势做联合 MBAR。
- **V2 / CIBS–OPES**：从每个物理 λ 态的重加权条件分布推导 `B_k(s)`；将不同状态的构象偏置**放进** log-sum-exp。不同于给整个混合系综套一个全局偏置。
- **V3 / Mechanism-aware controller**：将“λ 支持”“CV 构象交换”“真正的独立起点一致性”“target reweighting 支持”四个检查分离；失败时能回答**需要改 λ 混合、换 CV，还是继续独立采样**。

**第一篇新方法论文的最低核心命题：** 在相同物理 Hamiltonian、相同采样预算和明确计入训练成本的条件下，条件增强采样比通用混合偏置更可靠地修复多态 ABFE 的构象采样陷阱，且允许可审核、无捷径的自由能重建。

**最先运行：** HSP90-25 / w3（λ 0.4 → 0.2）的 V1 正向验证；与 HSP90-29 / w1、PWWP1-11 / w3 一起构成“容易修复/伪 CV/隐藏慢变量”的三分 benchmark。不从 34 系统全量开始。

---

## 1. 现有论文证据：哪些已经知道、哪些还不能声称

### 1.1 已有 AIBS 主文的全局结论

| 观察 | 实际含义 | 新项目应当继承什么 |
|---|---|---|
| Benchmark 包含 **34 个中性蛋白–配体体系 × 3 次独立重复** | 足以做方法横向验证，但重复数较少，不应把单体系成功等同普适性 | 保留相同结构、拓扑、随机种子和 cycle 定义 |
| 在线 IBS 的 **510 个 run-windows 中 17 个**出现窗口端点支持严重塌缩（min-state ESS < 20），AIBS 对配对窗口恢复支持 | AIBS 已解决一种**确实存在的** λ 混合问题 | 不重复把 λ 端点修复包装成 OPES 的贡献 |
| Complex-leg vdW 散布集中于少数窗口，w3 常见 | 适合只在部分 λ 窗口部署 OPES | Window-local bias，而不是全链条强推 |
| 已有单次运行 deletion/ESS 诊断抓不住全部异常重复 | 单 run 看似稳定并不等于正确 | 保留独立起点、重复和外部参考 |
| 只沿已有标记 CV 做 OPES 有时完全无效 | 关键障碍可能是正交/隐蔽变量 | 将 CV 的“因果有效性”作为单独验收对象 |

以上均为**既有论文结果**，不是 CIBS–OPES 新实验结论。

### 1.2 三个关键体系：新方法必须诚实地处理反例

| 体系 | 既有测试与证据 | 对新设计的要求 |
|---|---|---|
| **HSP90-25 / w3** | 在去耦端 λ=0.2，对平滑口袋水合数施加固定 λ OPES 后，两个起始结构的重加权水合 FES RMS 约 **0.14 kcal/mol**；但在 λ=0.4 仍有一个可复现的异常起点，约 **0.5–0.7 kcal/mol** 的差异，筛查 541 个局部特征未识别根因 | V1 首先证明**整段 w3 ΔF**恢复，而不能只展示 λ=0.2 的水合 FES；然后验证 λ=0.4 残留的慢变量 |
| **HSP90-29 / w1** | Asp83 contact 与窗自由能相关；固定 λ OPES 驱动 contact 交换仍未解决差异。Asn95 rotamer 与陷阱相关、是干预链中的重要因素但**不充分**。contact + Asn95 2D OPES 仍未消除起点差异 | 不能把“CV 发生大量跃迁”当成功；应测试隐藏构象、耦合条件和针对性 CV 扩展 |
| **PWWP1-11 / w3** | Gln47 χ1 多次跃迁，FES 仍依赖起点；C 末端 docking、Arg96 等结构变化伴随异常。交换 docking、溶剂重置等没有可靠消除差异；异常起点的 OPES 结果跨种子也不稳定 | 把“只偏置显眼标记”的失败当负对照；发展 CV 漏失检测与不确定性控制 |

**注意：** 原论文的固定 λ OPES 实验**没有给出从这些增强采样轨迹重算的完整窗口 ΔF**。这是新研究第一个必须补齐的证据链，不可将局部 FES 重合偷换为 ABFE 收敛。

### 1.3 现有结果支持的分类框架

- **A 类：λ 支持缺失。** 先修复 mixture placement/offset/tilt/跨窗重叠；OPES 不一定对症。
- **B 类：可识别、可控的构象屏障。** 如 HSP90-25 去耦端的口袋水合数；OPES 有明确机制靶点。
- **C 类：代理 CV 与隐藏慢模式。** 如 HSP90-29 contact + Asn95、PWWP1-11 Gln47；CV 边缘分布收敛不推出整体收敛。
- **D 类：尚未分类。** 现稿另有 λ 支持良好、AIBS 改善却尚未进行干预的窗口；不强行分到 B/C。

这些分类是**诊断标签**，不是以单一标准自动判定的物理定理。

---

## 2. 文献边界：项目究竟新在哪里

必须承认已经有：

1. **IBS**：Lin et al., *JCTC* 2026, DOI [10.1021/acs.jctc.5c01240](https://doi.org/10.1021/acs.jctc.5c01240)。少量人工混合态、逐态重加权，且原方法已有在线自适应。
2. **OPES_METAD**：学习所选 CV 的边缘概率密度，通过 KDE、压缩核和准静态 bias 做增强采样及重加权。见 [PLUMED 2.10 文档](https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__m_e_t_a_d.html)。
3. **OPES_EXPANDED**：本来就能构造多个温度/Hamiltonian 的扩展系综；它**不是**基于 KDE 的 OPES_METAD，不能把 IBS 的 log-sum-exp 伪装成全新结构。见 [PLUMED 2.10 文档](https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__e_x_p_a_n_d_e_d.html)。
4. **OneOPES ABFE**：Karrenbrock et al., *JPCL* 2024, DOI [10.1021/acs.jpclett.4c02352](https://doi.org/10.1021/acs.jpclett.4c02352)。用多副本、几何 CV 和多种增强采样降低对手调 CV 的依赖；因此“首次把 OPES 用在 ABFE”不成立。
5. **我们的 AIBS 论文**：已经给出分段冻结 generator、反向 tilt、augmented MBAR，以及 OPES 作为**诊断探针**的实证。

新方法应把贡献限定于下述可检验假说：

- **H1 — conditional rather than global bias**：以各 λ 物理分布而非仅以混合分布为学习目标，可改善各 target state 的构象覆盖，尤其当不同 λ 态的湿/干、rotamer 相对稳定性不同。
- **H2 — frozen-generator estimation**：把 OPES 的自适应学习和生产采样拆开后，实际用到的每个 generator 都可精确复算并交由 augmented MBAR；结果更容易审计，不以即时偏置的非平衡样本冒充平衡样本。
- **H3 — failure-aware control**：联合监测 λ、CV、独立起点与重加权退化，在错误 CV 上能**识别失败并停止夸大**。
- **H4 — GPU resident implementation**：借助现有原生 CUDA kit 减少 CV 及 bias 的跨设备流量；这是工程贡献，性能优势须实测。

**新颖性判定原则**：如果 V2 与现有 OPES_EXPANDED + OPES_METAD 的组合在数学上和性能上均等价，就只写成新的可复现实现/应用，不强行申请算法原创性；只有严格的 target 构造、控制策略与结果显著不同，才主张新方法。

---

## 3. 理论定义与符号约定

### 3.1 物理态、混合态与 correction

固定温度、固定体积下，用 \(x\) 表示全部模拟自由度，\(\beta=(k_BT)^{-1}\)。在窗口 \(w\) 内，有 \(K\) 个 alchemical 物理态。

- \(V_k(x)\)：用于动力学的第 \(k\) 个状态势能，包含原方案应有的约束、软核、与相关相互作用。
- \(c_k\)：若适用，该态的**常数**色散长程修正；目标物理势 \(U_k(x)=V_k(x)+c_k\)。只有在当前固定体积且 correction 为常数的情况下，它不改变力。
- \(b_{a,k}\)：第 \(a\) 个冻结生产 segment 对状态 \(k\) 使用的 offset，单位能量；offset 的整体常数移位只是 gauge。
- \(s(x)\)：可微、PBC 处理正确的向量 CV。实践上优先 1–2 维，避免未经测试的高维 KDE。

定义已有 IBS/AIBS generator：

\[
G_a^{\mathrm{IBS}}(x)
= -\beta^{-1}\log\sum_{k\in w}
\exp\big[-\beta(V_k(x)-b_{a,k})\big].
\]

相应瞬时 mixture responsibilities：

\[
\pi_{a,k}(x)=\frac{\exp[-\beta(V_k(x)-b_{a,k})]}{\sum_j\exp[-\beta(V_j(x)-b_{a,j})]},\quad \sum_k\pi_{a,k}=1.
\]

**必须校验**：与既有 AIBS 分段/导数/目标自由能实现保持完全一致，尤其要区分动力学中用的 \(V_k\)、分析时加上的 \(c_k\) 和 offset 的符号约定。

### 3.2 V1：全局 mixture OPES（最小可行版本）

\[
\boxed{\ G_a^{(1)}(x)=G_a^{\mathrm{IBS}}(x)+B_a\big(s(x)\big)\ }
\]

\[
\boxed{\ \mathbf F_a^{(1)}(x)
=\sum_k\pi_{a,k}(x)\mathbf F_k(x)
- \sum_\mu \frac{\partial B_a}{\partial s_\mu}\nabla_x s_\mu\ }
\]

这里 \(B_a\) 必须是本轮生产**冻结**后的 bias 函数。零 bias 精确退化到 AIBS；只保留单个 λ 态精确退化为该态 + CV bias。两者均为重要单元测试。

**V1 的局限**：默认 OPES 学到的是整个混合态的 \(P_{\mathrm{mix}}(s)\)；可能把主要 kernel 分给一个 λ 态最常见的盆地，而对另一 λ 态的缺失构象帮助不足。它是工程与估计链验证基线，不是主要创新终点。

### 3.3 V2：物理 λ 态条件分布驱动的 OPES

每个目标态有不同的 CV 边缘分布：

\[
p_k(s) = \frac{1}{Z_k}\int dx\,e^{-\beta U_k(x)}\,\delta[s-s(x)].
\]

希望在每个态上定义条件增强目标（示例：well-tempered）：

\[
t_k(s)\propto [p_k(s)]^{1/\gamma_k},\qquad \gamma_k\ge1.
\]

理想的单态 bias 差一个无关紧要的常数为：

\[
B_k(s)=-\beta^{-1}\log\frac{t_k(s)}{p_k(s)}
= \frac{1-1/\gamma_k}{\beta}\log p_k(s)+C_k.
\]

于是新 generator 定义为：

\[
\boxed{
G_a^{(2)}(x)=-\beta^{-1}\log\sum_{k\in w}
\exp\{-\beta[V_k(x)-b_{a,k}+B_{a,k}(s(x))]\}
}
\]

并定义新的 conditional responsibilities：

\[
\rho_{a,k}(x)=\frac{e^{-\beta[V_k-b_{a,k}+B_{a,k}]}}{\sum_j e^{-\beta[V_j-b_{a,j}+B_{a,j}]}}.
\]

相应力必须把**随 CV 变化的 bias 力放在每个 mixture 分量之内**：

\[
\boxed{
\mathbf F_a^{(2)}(x)=
\sum_k\rho_{a,k}(x)
\left[\mathbf F_k(x)-\sum_\mu\frac{\partial B_{a,k}}{\partial s_\mu}\nabla_xs_\mu\right]
}
\]

**两个重要的不可忽略的问题：**

1. \(B_{a,k}(s)\) 的**相对加性常数不是任意的**：每个 k 的常数相当于改变 offset，影响 mixture 的 λ 占比。需要统一规范化/重新平衡 \(b_{a,k}\)，并记录 gauge 与所有偏置版本。
2. 只知道 \(p_k(s)\) 但目标态缺失某个真正重要的构象盆地时，任何 KDE 都不能凭空发现它。必须通过多起点、温度/构象辅助采样或机制干预获得支持；此时应输出“不可判定”，而不是虚假低方差。

### 3.4 V2 为什么不等同于简单的 “IBS + OPES_METAD”

V1 只有一个 \(B(s)\)；V2 学习并作用于一组 \(B_k(s)\)，且它们置于 log-sum-exp 内。这意味着 *sampling responsibility* 同时受 alchemical 能量和 CV 状态条件化调节。在不同 λ 态有不同构象稳态偏好的情况下，这两种生成分布一般不相同。

但仍需与 OPES_EXPANDED 已有的联合 ECV/umbrella 构造严谨对照。**数学形式不同不自动意味着统计优势**；必须用 matched-budget benchmark 验证。

### 3.5 训练目标：不是简单地最大化 CV 往返次数

可定义分层目标：

\[
J = \underbrace{\max_k\widehat{\operatorname{Var}}(\hat f_k)}_{\text{目标态精度}}
+\alpha\underbrace{P_{\mathrm{support}}}_{\lambda\text{ 与 CV 支持}}
+\eta\underbrace{P_{\mathrm{disagreement}}}_{\text{独立起点不一致}}
+\zeta\underbrace{C_{\mathrm{wall}}}_{\text{总算力成本}}.
\]

这里各个分量需要独立设阈值及留出验证集。它是后续 controller 的**设计目标**，不应在第一版承诺能够稳定直接求导优化。特别警惕通过“所有重复都陷在同一盆地”虚假降低重复散布。

---

## 4. OPES 密度学习：训练数据到底来自什么系综？

### 4.1 估计混合系综和物理态不能混用责任权重

如果数据 \(x_n\) 来自多个已冻结生成势 \(G_a\)，采用 MBAR 对它们联合求解。在本节定义 reduced potentials：

\[
g_a(x)=\beta G_a(x),\qquad u_k(x)=\beta[V_k(x)+c_k].
\]

对于 \(N_a\) 个来自生成势 \(a\) 的生产样本，定义归一化目标态权重：

\[
\widetilde w_{n,k}\propto
\frac{e^{-u_k(x_n)}}{\sum_a N_a\,e^{\hat f_a-g_a(x_n)}}.
\]

对 \(n\) 归一化后得到 \(w_{n,k}\)。然后对 CV 做加权 KDE：

\[
\hat p_k(s)=\sum_n w_{n,k}K_{h_k}[s-s(x_n)].
\]

不能简单地使用 \(\pi_k(x_n)\) 当作**跨不同 OPES bias、不同 generator**的最终样本权重；\(\pi_k\) 仅描述当前未偏置 IBS mixture 内的条件比例。

### 4.2 偏置训练和生产估计严格分开

推荐执行节奏：

1. **诊断/预训练**：AIBS C/L/R 固定 generator 获得初始分布及多个起点。允许在线 OPES 学习，但此期间的非平衡片段仅作为训练数据或按经过验证的非平衡方法分析，**默认不进入主要 MBAR 生产估计**。
2. **冻结 snapshot**：保存 OPES kernel 列表、sigma、压缩状态、归一化常数、offset、bias cap、CV 定义、代码/参数版本。偏置从此不再变化。
3. **生产**：每个 segment 用其真正固定的 \(G_a\) 进行 NVT/NPT 一致性检查、热化/舍弃、生产；独立起点覆盖不同盆地。
4. **联合估计**：把所有固定生成势与全部物理目标态放入 augmented MBAR；按生成势版本分别计算 energy matrix。
5. **诊断后再训练**：如果不通过，利用上一轮生产数据提出新的 bias snapshot，开**新 segment**；绝不修改旧帧的“产生时 Hamiltonian”。

理论上即使时间变偏置全部可追溯，也不能直接把每一帧当作对应 bias 下的平衡样本。尤其在线更新与慢构象强耦合，最容易制造表面重加权的假象。

### 4.3 Reweighting/MBAR 中的常见坑

- **偏置能量必须逐帧、逐 snapshot 可复算**。只有记录“当时的 bias 标量”不足以评价其他生成势 \(G_a(x_n)\)。必须存可重放的 kernel snapshot、CV 与必要状态能。
- **MBAR 只接受其数学假设适用的数据**：冻结但未充分热化的非平衡过渡样本应排除。
- **相邻 λ 窗口可单独重建后相加**；公共端点保证相同物理态定义，不代表 across-window samples 自动属于同一分布。
- **目标态不是曾被动力学真实采样过的生成势也可以做 MBAR unsampled target**，前提是被样本支持。
- **c_k** 应按原 AIBS 实施，不能在 analysis 中加了又在 mixture offset 内重复修正。
- **重要性权重集中**、ESS 低、sample correlation、重复间系统差异必须分开汇报。
- 对于**无重叠/断连图**，不允许因为优化器给出数值而宣称已收敛。

---

## 5. 机制识别：从“论文解释了大部分 case”推进到自动检测

### 5.1 不能只训练一个 CV 分类器

建议建立独立于 OPES 的 `MechanismDiagnostics`：

| 检查 | 输入 | 输出 / 典型触发 |
|---|---|---|
| λ 支持 | 各态归一化权重、moment、端点占比、q(t) | 某端 ESS 极低 / 长时间停留 → A 类 |
| 构象覆盖 | 水合数、接触、扭转、结构簇、局部水位置 | 盆地缺失或分布不同 → B/C 候选 |
| CV 充分性 | CV 在切换时，其他慢特征是否还保持起点身份 | CV round-trips 很多但隐藏模式未交换 → C 类 |
| 多起点一致性 | 同一物理 Hamiltonian 下不同初态的 FES、window ΔF | 起点效应高于可解释的重复随机误差 → 未通过 |
| 物理态重加权 | target-state ESS、权重尾部、overlap connectivity | 看似采样好但物理 target 不受支持 → 未通过 |
| 时间稳定性 | 分块估计、不同起始时段、偏置 snapshot 扰动 | 未稳定或持续漂移 → 再验证 |

CV 一定要被**构象层面的干预实验**验证，不能仅因为 \(r\) 很高就认定它是 barrier coordinate。

### 5.2 具体到三种失败机制的处理

**HSP90-25 / 水合**：

- 原先的平滑 water coordination \(r_{on}/r_{off}=0.325/0.375\ \mathrm{nm}\) 作为第一候选；保留与 hard 0.35 nm water count 的对照。
- 优先 1D bias，分别观察 wet/dry、干湿跨越、λ=0.4 和 0.2 的 CV–state joint distribution。
- 如果去耦端恢复而耦合端仍偏离：不扩大 bias 强度遮盖问题，应引入局部水 site occupancy、配体朝向/口袋重排候选，并做独立干预。

**HSP90-29 / contact + Asn95**：

- 先复制原先的 1D contact 和 2D contact + Asn95，要求复现其起点依赖，作为负对照。
- 开展分层结构分析：Asn95/ Tyr51 / Phe128 / Gly98 联动、配体相对 Asp83–Thr174–Val140/Val176 面的位置、局部水位点，注意这些可能只是同一隐藏模式的投影。
- 优先依据**独立短程干预能否改变后续无偏 window ΔF**选 CV；不能用 2D FES 的局部稳定代替整体收敛。

**PWWP1-11 / Gln47 + C 末端**：

- Gln47 χ1 OPES 是既有失败基线；额外监控 Arg96、C-terminal displacement 与 Gln47–Tyr126 docking geometry。
- 评估 *solvent/structure coupled barriers*，包括空间分辨水密度，而非总水数。
- 如果 outlier seed 不可复现，先验证初始多起点、短时复位后的动力学稳定；不盲目增加高维 OPES。

### 5.3 候选 CV 搜索流程（V2 后半段再做）

```text
已确认可重现的异常窗口
  -> 统一物理 Hamiltonian、交换起点的干预实验
  -> 从 water-site / ligand pose / residue torsion / domain motion 构造候选
  -> 统计筛选（分组、留出起点、时间块独立）
  -> 同一预算下的单变量干预
  -> 对照（不偏置、伪 CV、随机等频次 CV）
  -> 通过才升级到 2D / conditional bias
  -> 再检测隐藏慢变量和目标 free energy
```

只有在多个局部手工候选均失败时才引入 tICA、VAMP、路径 CV 或学习型 CV；所有训练用数据与最终统计验证需分开，防止事后从 541 个特征里挑一个“看上去最相关”的 CV 后过拟合。

---

## 6. 算法执行方案：一个冻结段落即一个可审计生成势

### 6.1 V1 从最短可运行路径开始

```python
# 概念伪代码，非对现有 spilopelia/IBS API 的声明
systems = prepare_existing_AIBS_windows()

for window in systems.windows:
    generators = make_frozen_C_L_R_mixtures(window)
    pilot = run_pilot_segments(generators, independent_starts=True)

    diagnostics = analyze_lambda_and_config_support(pilot)
    if not diagnostics.needs_config_bias:
        continue_or_extend_plain_AIBS(window)
        continue

    cv = choose_prevalidated_cv(window, diagnostics)
    opes_training = train_OPES_on_IBS_mixture(
        cv=cv, initial_offsets=generators.offsets,
        diverse_starts=pilot.endpoints,
        samples_for_final_estimator=False,
    )
    frozen_bias = opes_training.snapshot_and_freeze()

    segments = run_frozen_generators(
        window,
        generators=[g.with_bias(frozen_bias) for g in generators],
        starts=diverse_independent_starts(pilot),
    )
    result = augmented_MBAR(
        segments,
        sampled_potentials=exact_generator_energies(segments),
        targets=physical_lambda_energies(window),
    )
    report = assess_overlap_ESS_drift_multistart(result)
    if not report.passed:
        emit_failure_label(report)  # 不因 CV 已经多次跳变就强制放行
```

**第一版建议：** 先让 OPES 训练只作用于 center generator；冻结后也先只生产 center + bias，与无偏 C/L/R 联合估计。通过了再扩到 C/L/R 各自带 bias；这样更容易定位 bug 与 overlap 问题。

### 6.2 V2 条件训练

训练轮 \(r\) 输入 frozen data \(D_r\)。先用 augmented MBAR 对每个物理 \(k\) 求 \(w_{n,k}\)，再估计 \(p_k(s)\)，构造状态对应的 \(B_k^{(r+1)}(s)\)。在同一规范下统一各态 bias 常数、重新选取 offsets 并做 mixture support test；**通过后才允许生产**新的固定 generator。

```text
D_r (fixed generators + energy matrix)
  -> MBAR state weights w[n,k]
  -> per-k weighted KDE p_k(s)
  -> regularized target t_k(s) and B_k(s)
  -> normalize gauges and update b_k for target occupancy
  -> assemble conditional LogSumExp G^{(2)}
  -> finite-difference force + overlap + bias-cap safety checks
  -> freeze snapshot and run fresh independent-start production
  -> D_{r+1} and held-out validation
```

必要的数值保护：weighted KDE ESS 下限、sigma 下限、kernels/neighbor-list 截断误差、bias cap、梯度上限、有限差分验证、低概率区正则化、未知 CV 区域停止扩展、条件标签丢失检查。保护规则自身会改变实际 bias，故必须反映在生成势能量计算中。

### 6.3 Controller 具体优先级

1. **先看物理 target λ 状态是否完整受支持**：如果否，优先调 IBS offsets/tilts/segment placement。
2. **再看不同起点在构象上是否混合**：如果否，检验 CV 是否能推动缺失盆地。
3. **再看重加权与采样误差**：ESS 不够或 overlap disconnected，追加独立固定 bias segments。
4. **最后才自动提议新 CV / 提高维度**：先审查证据，避免所有系统默认强行高维 OPES。
5. **不能确认就 fail closed**：输出“未收敛 / 需要新坐标”，不输出看似精确的 ΔG。

---

## 7. GPU 架构：把现有方法库作为执行底座，而不是重复发明 PLUMED

这里假设已有可被 OpenMM 原生 CUDA 路径调用的 CV 与梯度实现；**其具体现有 API、内部内存结构及支持 CV 名称在本稿中不作未经验证的断言**。

```text
OpenMM CUDA: positions / box / pairlist
   |
   +--> physical alchemical energies & forces V_k, F_k
   |       |
   |       +--> [IBS/CIBS LogSumExp + responsibility]
   |
   +--> GPU CV engine: s(x), grad_x s(x)
   |       |
   |       +--> [OPES kernel bank + B_k(s) + dB_k/ds]
   |
   +--> combine into physical force buffer
   |       |
   |       +--> integrator (avoid forced host-device trips each MD step)
   |
   +--> asynchronous/coarse-stride monitoring & snapshots
   |
   +--> offline exact generator re-evaluation -> MBAR/diagnostics
```

### 7.1 分层模块接口建议

| 层 | 责任 | 不应该负责 |
|---|---|---|
| `cv_cuda`（既有 kit） | \(s(x)\)、\(\nabla s\)、PBC、可微水合/contact/dihedral、kernel ABI | 自由能方法学解释 |
| `bias_opes` | KDE、weighted KDE、compressed kernels、值/梯度、freeze/restart | 决定某个 CV 有无物理因果性 |
| `ibs_mixture` | \(V_k\)、\(F_k\)、offset、logsumexp、责任权重 | 自己重写 CV 内核 |
| `conditional_bias` | 不同 \(k\) 的 \(B_k(s)\)、gauge/occupancy 协调 | 替换物理 \(V_k\) |
| `generator_registry` | 每个 snapshot 的可复现 ID/哈希、偏置状态、target definition | 在线随意改旧 frame identity |
| `estimator` | MBAR、目标权重、overlap、ESS、置信区间 | 仅按 CV jumps 断言准确 |
| `controller` | 按诊断增加 segments、提出 CV 候选、停止条件 | 将未知系统自动判为成功 |

### 7.2 性能优化先后顺序

- **P0**：GPU 端可微 CV + OPES 值与导数正确，CPU reference 单元测试通过。
- **P1**：不让每 MD 步都把 positions / CV 送到 CPU；小数据的**低频**控制更新或 checkpoint 可以合理发生，不要执着“绝对 0 次主机通信”。
- **P2**：多 \(k\) 值与梯度复用、fused weighted accumulation、合并 kernel bank、压缩核与受控表大小。
- **P3**：当 kernel bank 增长，测算 direct summation vs kernel neighbor list / tiling，控制 register pressure 和 launch count。
- **P4**：实际测 mixed-force 的显存带宽、occupancy、全步 ns/day、energy matrix 的离线重算成本；不仅报告 CV kernel 自身微秒。
- **P5**：多 GPU、多 walker、shared bias update 只在单 GPU 正确性和统计检验通过后考虑。

**对 PLUMED 的公平比较**：同一 MD engine、CUDA、force field、体系、时间步、温控、CV 定义、CV 更新频率、bias 频率和等价统计目标；公布包含准备、训练与后处理的总成本。不能把 PLUMED 的 Python/host 配置问题与 native kernel 的最佳路径随便对打。

---

## 8. 正确性与可重加权验收：这是项目的红线

### 8.1 单元测试

- `B=0` 时 V1/V2 完全退化到原 IBS/AIBS 能量与力。
- `K=1` 时退化到单态 + bias，重加权回到该态无偏 target。
- `B_k = B` 对所有 k 一致时 V2 = V1（至浮点误差）。
- 人工两个/三个状态的 1D、2D 解析势：known ΔF、双稳态、orthogonal hidden barrier、不同状态的盆地偏好。
- 所有力比较 CPU/高精度 reference 的中心差分，覆盖 CV 临界点、周期边界、kernel cutoff、sigma 极限、bias cap 和高斥力区。
- 针对 offset gauge 变化检查分布恒等性与恒力结果；对 k-specific bias 常数检查相应 offset 补偿后的等价性。
- GPU restart checkpoint 测试恢复之后的 bias 和能量一致。

### 8.2 统计验收（必须成套报告）

| 项目 | 不能以什么替代 |
|---|---|
| 真实物理 λ 态的 target ESS、权重分布和 overlap connectivity | 不能只看 mixture responsibility 的均值 |
| 多起点 window ΔF 的 SD/CI 及外部 reference | 不能只看同一 run 内 MBAR σ |
| 块分割 drift、不同训练/生产段的一致性 | 不能只看 OPES KDE 的 `nker`/`zed` 稳定 |
| 隐藏构象的往返数、转移网络与局部 FES | 不能只看一个被偏置 CV 的 round trips |
| 总 GPU-hours/有效精度、失败率与训练/分析成本 | 不能只看某次 CUDA kernel 占用率 |
| 对错误 CV 的 fail-safe 能力 | 不能只公布成功的 HSP90-25 |

**内部首轮工程门槛（建议值，不是通用统计学法则）：** 每个目标态 effective count 不低于既有 AIBS 的 support 下限（20），且必须再做更高阈值敏感性；相同起点用多个种子、不同起点互换，窗口 ΔF 重复散布的置信区间需与独立高预算参考相容。对最难窗口允许结果写为失败。

### 8.3 正确统计成本的核算

生产 ns 仅是一部分。至少同时报告：

\[
C_{\mathrm{total}} = C_{\mathrm{prep}} + C_{\mathrm{training}} + C_{\mathrm{equil}} + C_{\mathrm{production}} + C_{\mathrm{reweight}}.
\]

对同一计算资源和误差目标，报告 \(C_{\mathrm{total}}\) 与“达到参考一致性的成功概率”；对未收敛系统采用右删失/失败计数，不通过事后剔除提高速度比。

---

## 9. 实验矩阵：从三种经典失败模式向全 34 体系扩展

### 9.1 方法对照（保持物理态与分析定义一致）

| 代号 | 方法 | 检验目的 |
|---|---|---|
| M0 | AIBS 原冻结 C/L/R，无构象 bias | 基线（复现旧文） |
| M1 | 固定 λ OPES_METAD（已有工作方案） | 验证物理构象 CV 的实际作用；不直接算整窗 ΔF |
| M2 | **V1：AIBS + 共享 frozen OPES** | 端到端可运行、可重加权验证 |
| M3 | **V2：CIBS + λ-conditional frozen OPES** | 本项目关键假说 |
| M4 | OPES_EXPANDED + 配置等价 CV 增强策略 | 最接近的已有扩展系综对照 |
| M5（可选） | HREX/OpenFE 的相应构象增强版 | 研究方法比较，而非强制做全量 |
| M6（消融） | V2 去掉条件项 / 只用错误 CV / 不冻结偏置 | 证伪关键假设，在线生产估计须采用正确的非平衡处理或只作采样比较 |

### 9.2 第一批体系与清楚的决策问题

**E0 / 数学与 OpenMM test system**

- 多盆地 2D 模型：一个轴是 alchemical state，另一轴为可见构象；再加入不在 CV 的隐藏正交坐标。
- 目标：先证明 V2 能在 state-dependent basins 上超越 V1，并能在隐藏坐标反例上如实报告失败。

**E1 / HSP90-25 w3 — positive control**

- 先复制原 AIBS w3 六态、两端 λ=0.4/0.2 的水合现象；候选 CV 为平滑水合数。
- 配对 M0/M1/M2/M3，对每个起点同预算；记录水合 FES 与**整个 w3 ΔF**。
- **Go 条件**：两端与中间 λ 态都受支持、独立起点的 ΔF 更一致、相对于高预算参考不偏；不能仅复现 0.14 kcal/mol FES RMS。
- **风险**：λ=0.4 的剩余隐变量可能让 V1/V2 都失败。这种失败正好指导 E2。

**E2 / HSP90-29 w1 — deceptive CV control**

- 先对照 contact only、contact+Asn95 的既有未解决结果；随后用 held-out 数据选择一个机制候选。
- 同步观察窗口 ΔF、contact/rotamer、未知模式 proxy；证伪“偏置 CV 多次跃迁必然收敛”。
- **Go 条件**：有物理干预证据表明新坐标有助于最终窗口 ΔF，而不是只改变图形。

**E3 / PWWP1-11 w3 — hidden-mode & instability control**

- 以 Gln47 χ1、Arg96 与 C-terminal docking 为候选结构轴；优先检验不同起点的不稳定性和更慢结构关联。
- **Go 条件**：独立种子能够重复获得相同自由能结果，或者方法可靠给出“无法确认”的判定；允许不成功。

**E4 / 泛化**

- 加入现稿 λ 混合慢但被 AIBS 修复的对照，以及其他 λ 混合良好但散布高的 HSP90/CypD/PWWP1 系统。
- **最终**扩展 34 个中性体系三重复；明确算法开发集、调参集与留出验证集，防止把旧 benchmark 全用来训练 controller。

### 9.3 预算与公平性

优先复用旧文 0.5、2、4、8 ns 分段层级作对照，但这些是**已有 benchmark 的参考时长，不是自动足够收敛的生产长度**。以 10 ns 固定 λ OPES 为可复现实验参照；每个新方法匹配累计生产、预训练、thermalization 与能量评估的 wall-clock 和硬件占用。

建议按照以下顺序进行：先做三个体系**每个 3 个独立起点**的小样本机制测试，再依据误差与效力分析确定扩展所需重复数；只靠 n=3 很难分辨 0.2 kcal/mol 的细微优势。允许成功案例演示，但不能以演示替代群体统计结论。

---

## 10. 开发里程碑、验收与止损机制

### Milestone A — 可复用 bias 基础设施

**交付**：在已有 GPU CV 方法库中增加可冻结 OPES kernel bank、值/梯度、可复现快照；1D water coordination 与 1D torsion 测试通过。

**退出门槛**：解析模型中的能量、力、分布、重启可重复；单态 + bias 严格重加权。**先不追求性能胜出。**

### Milestone B — V1 端到端

**交付**：IBS mixture + global OPES 生成势、生产片段记录、multi-generator augmented MBAR；HSP90-25 w3 水合模式复现，并首次得到增强采样后的完整窗口 ΔF。

**退出门槛**：模型 + 真实体系的物理目标重加权正确；独立起点对照能区分水合端已修复与剩余问题。

### Milestone C — Conditional OPES 核心算法

**交付**：per-state weighted KDE、\(B_k(s)\)、bias/offset gauge 协同、数值稳定 conditional LogSumExp 和 CUDA forces。

**退出门槛**：toy model state-dependent landscape 上严格优于/不劣于 V1 参照，并通过能量/力/MBAR 验证；HSP90-25 进行固定预算对照。

### Milestone D — Failure-aware diagnostics

**交付**：λ supports、target overlap、CV sufficiency、多起点一致性和 stop/restart 诊断报告；将 HSP90-29 与 PWWP1-11 明确纳入负对照。

**退出门槛**：错误 CV 时不给“已收敛”误报；增加 CV 必须伴随物理干预证据。

### Milestone E — Benchmark & methods manuscript

**交付**：对照方法、消融、全 wall-clock 预算、配对随机起点、多体系验证、核对 OPES_EXPANDED/OneOPES 创新边界、可重复的示例输入。

**退出门槛**：按预注册主要指标评估，即使性能不优也如实汇报；若 V2 没有稳定统计优势，则保留 V1 工程发布而不强投“新方法效率革命”的论文。

**停止条件**：状态空间无共同支持；偏置导致积分/约束不稳定；超过预算仍无法消除起点差异；核数增长使 GPU 总步速不可接受；或者在固定预算下 V2 与已知方法等效。停止是明确的研究结果，不应伪造更好数字。

---

## 11. 代码布局建议（与现有项目各司其职）

```text
cibs-opes/                         # 新方法仓库或 IBS/AIBS 研究分支；不必全部塞进 kit
├── theory/
│   ├── reference_potentials.py     # 小体系数值 reference
│   └── derivations.md
├── core/
│   ├── frozen_generator.py
│   ├── mixture.py
│   ├── conditional_bias.py
│   ├── snapshot_registry.py
│   └── opes_adapter.py            # 对已有 GPU kit 的适配
├── controllers/
│   ├── state_support.py
│   ├── cv_sufficiency.py
│   ├── restart_policy.py
│   └── adaptive_allocation.py
├── estimators/
│   ├── augmented_mbar.py
│   ├── overlap.py
│   └── uncertainty.py
├── benchmarks/
│   ├── toy_hidden_barrier/
│   ├── hsp90_25_w3/
│   ├── hsp90_29_w1/
│   ├── pwwp1_11_w3/
│   └── cross_system/
├── tests/
│   ├── test_force_finite_diff.py
│   ├── test_bias_gauge.py
│   ├── test_restart_bitwise_or_tolerance.py
│   └── test_mbar_targets.py
└── docs/
    ├── method.md
    ├── benchmark_protocol.md
    └── reproducibility_checklist.md
```

**项目边界：**

- **GPU CV kit**：通用工具基础设施，单独发布、推广、测试性能。
- **IBS/AIBS/CIBS–OPES**：新的采样与统计方法，保持物理逻辑和估计器作为研究核心。
- **HamiltonianIR**：将来可做 generator/target 语义注册与跨引擎验证；**首版不要因“大平台兼容”拖慢三体系验证**。
- **其他长程/DEXP/MLP 项目**：不要在第一次 IBS–OPES benchmark 中同时改 Hamiltonian，否则原因无法归因。

---

## 12. 与当前 AIBS 论文的分割及投稿故事

### 已有论文（应独立完成，不用为新项目重写结论）

题旨：*Origins of Repeat Scatter in ABFE — two failure mechanisms diagnosed using AIBS and interventions.*

- 交代 online IBS 的 λ collapse；AIBS 的冻结生成势如何修复部分支持。
- 交代 configurational trapping 在 λ 混合良好时仍存在。
- 固定 λ OPES 作为**机制诊断**；只在已经得到证据的位置声称水合陷阱被解除。
- 诚实说明不能从 single-run flags 或简单 CV crossing 自动证明 ABFE 收敛。

### 新论文（需要独立结果才能成立）

**候选标题 A**：*State-Conditional Enhanced Sampling in Integrated Boltzmann Ensembles for Reliable Alchemical Free Energies*

**候选标题 B**：*From Sampling Diagnostics to Controlled Repair: Conditional OPES for Alchemical Mixture Ensembles*

四段叙事：

1. 为什么 λ-state overlap 与正交构象障碍需要**两种**控制机制；现有 AIBS 数据提供真实案例。
2. 给出 shared-bias 和 conditional-bias 两种严格定义、冻结 generator 与可重加权估计器。
3. 证明正确性与失效识别（toy model + HSP90-25 + HSP90-29 + PWWP1-11），包括失败 case。
4. 提供 matched-cost 跨体系效率、正确率、误差校准，以及 GPU-native 实现的成本说明。

**真正的新结果必须是：** 完整窗口/完整 ABFE 估计的精度与可靠性提升，而不是“终于能把 OPES 插入一个 GPU plugin”。这也更符合方法学期刊的论证要求。

---

## 13. 推荐立刻执行的任务顺序（唯一主线）

1. 从现有 HSP90-25 w3 的**同一软核、Boresch、six-state energies 和起点**复制一份 V1 测试；无偏 C/L/R 保留原始对照。
2. GPU kit 接上独立的 `OPES_BiasSnapshot`，冻结后所有生成势能量可重算；做 1D toy + 独立力检查。
3. 第一轮仅在 **C mixture** 上添加 OPES，生产后用 augmented MBAR 求完整 w3 ΔF，排查 target state ESS。
4. 扩展 C/L/R bias 与多起点；对比 λ=0.2 与 λ=0.4 两端水合和残留差异。
5. 再实现 per-k conditional density 与 \(B_k(s)\)；先在已知解析态验证比 global bias 多获得什么。
6. 用 HSP90-29 / PWWP1-11 检验 fail-closed 诊断，**不立即做高维 kernel 轰炸**。
7. 最后横向评估 OPES_EXPANDED、原 AIBS 和新方法，才扩全 34 体系。

> **一句话定位：** 旧 AIBS 论文回答 *“ABFE 的重复为什么会偏？”*；新 IBS–OPES 项目回答 *“在不破坏严格自由能重建的前提下，能否按失败机制主动修复它，并知道什么时候修不好？”*

---

## 14. 资料来源与知识边界

**内部依据**：用户最新 `AIBS_Manuscript_MainText.md`、`AIBS_SI.docx`；具体值、样本量、已完成/未完成测试应以这两个稿件及其运行产物为准。所列 CIBS–OPES 结果与性能均为**拟验证假说**，不是已经获得的数据。

**外部对照**：

- Lin, X.; Xia, Y.; Zhang, J.; Gao, Y. Q. *Integrated Boltzmann Sampling: A Few-State Approach for Efficient Multistate Free Energy Calculations.* **J. Chem. Theory Comput.** 2026, 22, 818–830. https://doi.org/10.1021/acs.jctc.5c01240
- OPES_METAD, official PLUMED 2.10 documentation. https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__m_e_t_a_d.html
- OPES_EXPANDED, official PLUMED 2.10 documentation. https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__e_x_p_a_n_d_e_d.html
- Karrenbrock et al., *Absolute Binding Free Energies with OneOPES.* **J. Phys. Chem. Lett.** 2024, 15, 9871–9880. https://doi.org/10.1021/acs.jpclett.4c02352
- PLUMED OPES_METAD reweighting tutorial. https://www.plumed.org/doc-v2.9/user-doc/html/opes-metad.html

**尚待核实的部分**：kit 的具体公共 GitHub 目录/API、CUDA 内核已有实现、当前 bias 类型与 GPL/许可兼容；这些需要直接读取实际仓库而不是仅依据名称推断。偏置快照与 kernel compression 的工程细节以已运行代码和数值验证为准。

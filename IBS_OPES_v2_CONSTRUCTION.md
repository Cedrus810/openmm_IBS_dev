# IBS–OPES / CIBS–OPES 施工文档

> **v0.10 · 2026-11-18 · opes 分支施工规范**(变更见 §8)
> 上游研究文件:`IBS_OPES_v2_Research_Design.md`(v2.0,2026-11-13),本文件把研究设计落到本仓库的工程实施。
> 冲突裁决:用户当期指令 > 本文件 > 研究设计稿 > 各仓库 CLAUDE/README。

---

## 0. 红线(最高优先级,违反即停)

1. **openmm-ES 绝对只读。** `/home/ruigengji/openmm-ES` 一个字节不改(代码、配置、build、docs 都不改)。**任何适配需求——哪怕只是 import 用法不顺、想加一个参数——立即停止并找用户**,不得自行绕过、不得 fork、不得 vendor 副本。(用户 2026-11-14 明令)
2. **ABFE_IBS 本地目录不碰。** `/home/ruigengji/ABFE_IBS/ABFE_IBS` 是运行环境;主线对照数据只读引用,不得写入。
3. **molink 不碰。** V1/V2 用表路径注入,不涉 MOLINKForce;若未来需要原生 CUDA 偏置内核,单独找用户评审。
4. **禁改环境。** pip/conda/module/环境变量一律不动(全局规矩 2026-10-27)。因此本施工**不得引入 openmm-torch 等主线环境没有的依赖**;依赖需求出现即找用户。
   - 【v0.3 事实更正,2026-11-14 实测】本项目环境 = `openmm_dev`(用户:"IBS-OPES 就是 openmm_dev"),其中 `import openmmtorch` 可用(openmm-ES `CLAUDE.md:45` 记 openmm-torch 1.5.1)。"主线环境没有 openmm-torch"这一前提**不成立**。D1/D2 是否改走 TorchForce:**待用户定**,在此之前仍按纯 OpenMM 表达式施工。
5. **Git 纪律。** commit/push 需用户当次允许;推走 gh(已验:Cedrus810);**只推 opes,绝不推 dev/main**;commit 无 AI 署名、按逻辑拆分;远端操作走 /tmp 临时克隆。
6. **数值诚实红线。** 在线/训练期非平衡片段默认不进主要 MBAR;所有生成势能量逐帧可复算;对错误 CV fail-closed,不输出虚假 ΔG(研究稿 §4.2/§8)。

---

## 1. 基线与三方边界

| 仓库 | 角色 | 基线 | 本项目权限 |
|---|---|---|---|
| `Cedrus810/openmm_IBS_dev`,本地 `/home/ruigengji/IBS-OPES`,分支 **opes** | 开发宿主(基于 dev @ `84377bc`,2026-11-08) | ibs_engine.py / abfe_pipeline.py / abfe_core.py / stage2_* 全套 | **唯一写入点**;最终合回 dev |
| `/home/ruigengji/openmm-ES`(spilopelia) | GPU CV kit + OPES 语义参考 | om_sampling 0.1.0;ost_geom_bias 0.8.3;PLUMED 2.10(仅 181 节点,禁重编译) | 只读 + import;适配需求立即找用户 |
| `/home/ruigengji/molink` | 底座(调度/ABI),无物理 | MOLINKForce abi v0.1;KERNELCRAFT V0 | 只读;本阶段不依赖 |
| `/home/ruigengji/OuterUS` | 背景参考(EXP-031 集成伞窗;SERT 伞形采样 / 固定-λ / HREX 实验) | — | 只读参考,不作依赖、不作验收对象(用户 2026-11-14:"OuterUS 以后只当背景参考") |

**环境**:`openmm_dev`(`/home/ruigengji/miniforge3/envs/openmm_dev/bin/python`),生产环境,不装不改;测试 `$PY -m pytest tests/ibs_opes -q`。

**引用方式(决策 D0)**:`sys.path` 显式指向 `/home/ruigengji/openmm-ES/src`,以 config 项承载、**默认关**;合回 dev 时零冲突。禁止 vendor 拷贝(漂移)。

**dev 侧已知事实锚点**(施工引用,merge 前需复核行号):
- `IBSBiasForce`(`ibs_engine.py:6659`),Group-1 `CustomCVForce`,逐态判别式 `X_k = cv_k_int + cv_k_rest + A_k·(residual_basis − U_offset) − f_k`,max-pivot LSE;`OPENMM_CUSTOM_CV_MAX_VARIABLES = 32`(`:5467`)。
- 挂接先例:`with_residual_basis`(`:6681`)——额外共享 Force 注册为**恰好 1 个 CV**,逐态系数 `A_k`,不用时字节恒等(XML-diff 回归,`:6662-6678`)。
- 窗口/生成器:`stage2_rounds.first_round_specs`(C/L/R,tilt 0/+1/−1);阈值 ESS≥20、top-1%≤0.35(`stage2_rounds.py:41-42`)。
- 联合估计:`GlobalMBARAnalyzer.solve_stage_integrated`(`ibs_engine.py:23288`),row0=采样分布,rows1..K=物理 target;LRC `c_k` 走 TRADITIONAL_LJ_LRC_PROTOCOL_VERSION=3(`:4581`)。**review1 要求 offsets re-centering 排除尾部常数(C(F−c) 而非 C(F))——本分支分析路径按修正实现,且不改主线无偏路径的行为。**
- 版本纪律:`IBS_BIAS_PROTOCOL_VERSION`(现 33,`:7685`);动采样哈密顿量必须 bump + 收窄 cache 兼容集;`docs/METHODS.md` 被 `tests/test_doc_staleness_contract.py` 钉住。
- 种子:EXP-019 账本按 (leg,phase,stage,window,stream,attempt) 域分离(`:122`,`:156`)。


### 1.1 用户的话(逐字,2026-11-14)

- "我写的论文恰恰已经证明：λ 混合正常，并不意味着构象采样正常 …… 所以我认为 Conditional OPES 是 很重要的原因在这里"
- "全局偏置可能不对症 对的 我同意但是  不给opes 加水 是不行的"(Claude 注:即口袋水合数是 OPES 的必选 CV)
- "你看理论上 就是 λ 0.4 0.2 这附近 用 是合理的"
- "是因为 vdw 高进不去   低全进去了。。。"
- "所以几个盆的问题是 opes来解答的"
- "我 的 想法 其实还是 想要 利用 IBS 已有的 \(\pi_k(x)\)，估计不同 λ 条件下的构象分布，构造 λ-dependent bias  这套。。。但是前者先做完"(Claude 注:"前者" 指本次文档修订)
- "0.4–0.2 之外还有慢成分（ 这个 没办法了  但是我们的确能解决很大一部分问题了。。。 （这个方案其实是给sert 解决的 sert 的确相关"(针对文末未确认节第 5 条)
- "是的。。。 你会发现  它是有这个问题的"(回答"要把 SERT AMI 的 w3–w4 定为首个验证体系,写进施工文档正文吗?";Claude 注:据此 §4 B1–B3、§5 改绑 SERT,HSP90-25 降为第二正对照 B3b)
- "然后我们的 opes 最大好处是损耗小。。。 这点同意吧。。。"(Claude 的回应与依据见文末未确认节第 6 条)
- "然后 还有一个好处是 我们的 ibs  的 fk 就是热力学的 能量"(见未确认节第 7 条)
- "是的 也就是 分析的时候 我甚至不需要全跑全窗 就好了 同意吧"(见未确认节第 8 条)
- "对头对头   简单说 我们这样 方便分析。自己能量跑到哪个盆里了"(见未确认节第 9 条)
- "总之 这些逻辑 先给落盘"(Claude 注:据此写入 v0.5)
- "对的 然后 我们可以准备然后 总体来说 我们还是 相当于 对面隔壁stage1 的生产对照 同意吧"
- "oooi 我们stage2 是叫做 V2:逐态条件偏置"(Claude 注:stage1 = OuterUS 窗口在跑的 IBS 窗口 + 全局 nw 在线 OPES;stage2 = V2。V2 的训练输入按研究稿 §6.2 是冻结生成势数据 D_r + augmented MBAR 权重,stage1 的在线数据能否直接作训练输入待用户定)
- "2 我觉得 特别奇怪？ 你说是不是 为什么要冻结呢？"(针对"V1 冻结 → 生产"作为 V2 训练数据的中间步)
- "理论上 我觉得  整个IBS-OPES 是一个在线项目  emmm  这个玩意儿我们会看ibs一眼？"
- "可以试试   对 但是 我们的  opes 不是和ibs 是垂直的俩东西吗 本质上 v2 采的叫做构象？"(Claude 注:"可以试试"回答的是"stage2 按 V2 在线预热 → 收敛冻结 → 固定生成势生产,照主线 IBS 的 converge-then-freeze")
- "但是我总感觉 理论上 opes和ibs是俩垂直但是 主要是opes隐变量抓不住"
- "你先试试 toy"(Claude 注:回答的是"在 toy 上加隐坐标 y,试 (λ, CV) 双重混合")

### 1.2 已有实验证据:口袋水合 N 的偏好随 λ 翻转(只列实测数,出处可查)

> **【2026-11-17 待用户确认】** OuterUS 窗口交接 `OuterUS/docs/HANDOFF_2026-11-17_sert_us.md` 记:HREX 的所有数值已撤回(没收敛),并转述用户原话"我是IBS  和HREX 没关系的采样";又转述"我就要做 λ 0.6-0.4"……"整体做 opes采样  +0.4-0.2 整体",该窗口在跑 SERT AMI 的 w2(0.6→0.4)、w3(0.4→0.2)。以上为转述,本窗口未在用户消息中见到原文。本节 SERT HREX 一行、§4 B1/B3 的 SERT 窗口(w3–w4)与 HREX 分界数、文末未确认节第 6、9 条中的 HREX 数字,在用户确认前不作依据。

| 体系 | 实测 | 出处 |
|---|---|---|
| HSP90-25 w3(固定 λ,沿 N 的 OPES,每条 10 ns) | 湿−干 ΔG(N>13 vs N<11):λ=0.2 为 −7.56 / −6.94 kJ/mol(rep3 / rep1 起点,偏湿);λ=0.4 为 +6.30 / +2.70(偏干)。两起点 F(N) RMS:λ=0.2 0.58,λ=0.4 2.74 kJ/mol | `ABFE_IBS/ABFE_IBS/experiments/2026-11-01_hsp90_25_w3_hydration_opes/PLAN.md`「结果」节 |
| HSP90-25 w3,λ=0.4 多起点 | 9 个起点湿−干 +0.02 ~ +6.76 kJ/mol;更正后:多数散布与 2.5 ns 块噪声同量级,唯一可复现偏离是 rep3_w3 起点(两次 +4.6、+4.9),541 个局部特征中无对应 | 同上「A 结果」「D 结果」「更正」节 |
| SERT AMI r5 w3–w4(λ_vdW 0.4→0,11 态) | 固定-λ 干 / 湿起点 w3+w4 差约 53 kJ/mol、双向迟滞;11 态 HREX 两种起始分配 11.6 / 9.0 kJ/mol(ABFE r5 42.3,低档 r6 8.7),收敛后 λ 0.4–0.24 干(6–10 个水)、λ ≤ 0.16 湿(20–22 个),分界交换率 0.11–0.13 | `OuterUS/docs/SUMMARY_2026-11-07_sert_us.md` 11-13 / 11-14 补 |
| SERT λ=0 端点普通 MD(5 ns) | 低档起点 0.2 ns 内约 20 个水;高档 AMI r5 约 1.2 ns 追上,AMI r7 前 3 ns 停在 4–8,ATO r5 停在 14–18 | 同上 11-11 补 |
| HSP90-25 第二坐标筛选 | rep3 缺湿构型,二维条件分解对所有候选不灵敏(无偏数据重加权补不出未采到的构型) | `PLAN.md`「B 第二坐标筛选」 |

---

## 2. 核心架构

### 2.1 V1:全局偏置进 LSE(数学)

把冻结的 OPES 偏置 B(s) 经 `with_residual_basis` 式钩子注入 Group-1 CustomCVForce:

```
X_k = cv_k_int + cv_k_rest + A_k·(B(s(x)) − U_off) − f_k,   V1 取 A_k ≡ 1
G_a^(1)(x) = −β⁻¹ log Σ_k exp[−β X_k] = G_a^IBS(x) + B(s) − U_off
```

- 各判别式获得**同一**增量 → softmax 责任 π_k 与无偏情形**逐点相同**;
- 力:`F^(1) = Σ_k π_k F_k − ∇B(s)`,与研究稿 §3.2 逐项一致;CustomCVForce 自动经 CV 梯度传播 ∇B;
- `U_off` 是 gauge,并入 offset 记录。

### 2.2 V2:逐态条件偏置(数学)

每态一个 B_k(s) CV,系数对角(A_jk = δ_jk):

```
X_k = … + B_k(s) − U_off,k − f_k
G_a^(2) = −β⁻¹ log Σ_k exp[−β X_k];   ρ_ak = softmax_k(−β X_k)
F^(2) = Σ_k ρ_ak (F_k − ∇B_k)
```

- ρ 随偏置变化——这正是 V2 的目的(sampling responsibility 被 alchemical 能量与 CV 状态同时条件化);
- **gauge 问题(研究稿 §3.3-1)**:B_k 的加性常数等价于改 b_k,改变 λ 占比 → `conditional.py` 统一规范化 + offset 再平衡 + mixture support test,全部记录进 snapshot manifest;
- **CV 预算账**:每态现有 ≤2 CV(双 CV 形态)或 1 CV(omit_zero_rest_cvs),V2 每态再 +1。六态窗(w3):约 12+6=18 ≤32 ✓;≥13 态双 CV 窗口会超 → **V2 只部署到小窗口**;超预算属主线扩展,单独评审。施工前先用实际 window config 核对当前占用(不凭本表断言)。

### 2.3 偏置的物理渲染(决策 D1)

**B(s) 渲染为 1D 表**(`Continuous1DFunction`,非周期轴端点按 8-ulp 内拉语义,参照 openmm-ES N1–N4),注入路径:

```
Group-1 CustomCVForce
 └─ 共享 bias Force = CustomCVForce("bias_cv")   ← 每态判别式经 A_k 引用它
      ├─ s(x) 的 OpenMM 原生表达式 CV(见 D2)
      └─ tab = Continuous1DFunction(冻结 B 表)
```

- 段边界 commit:`setFunctionParameters + updateParametersInContext`(openmm-ES path B 已验证此 commit 语义);
- **冻结表 = 能量定义本身**:MBAR 逐帧复算用同一张表插值,保证采样与重加权自洽;样条对 kernel 截断导数跳变的平滑(openmm-ES physics_contract §5.1,O-V2/O-V4)被显式接受并记录进 manifest(表版本号进哈希);
- **不引入 TorchForce/openmm-torch**(红线 4)。

**决策 D2:s(x) 的 OpenMM CV 实现。** 首选 100% OpenMM 表达式(V1 的 1D 平滑水合数 = Σ_水氧 [1 − Π_配体重原子 (1 − S)](openmm-ES `kind: hydration` 同式;v0.2b 更正:原文误写为"口袋水 × 蛋白原子对"),CustomCompoundBondForce/CustomCVForce 可表达,口袋水集合小、pair 数可控);备选是仿 `plugins/LocalManyBodyResidual` 的原生插件。若两条路都不行而需要 openmm-torch → 触发红线 1/4,立即找用户。

### 2.4 训练-冻结-生产-联合估计数据流

```text
[M0 无偏 C/L/R 冻结 generator 生产]           ← 主线既有能力,不动
   → 诊断:λ 支持 + 构象覆盖(是否需要 bias,needs_config_bias)
   → [V1 训练段] 在冻结 mixture generator 下在线/离线学习 kernel bank
        (非平衡片段只作训练数据,不进 MBAR)
   → freeze:kernel bank → B 表 → snapshot manifest(sha256+语义字段)
   → [V1 生产段] 冻结表 commit 后独立起点生产
   → [联合估计] 能量矩阵:row0 = E_base + B_table(s(x)) − offset
                 rows1..K = U_k = V_k + c_k
   → 诊断 → 不通过则新 snapshot 新 segment,绝不改旧帧的产生时 Hamiltonian
```

**决策 D3:训练器自研,不接 openmm-ES Sidecar。** 理由:(a) V2 的 per-k 加权 KDE 吃 MBAR 权重 w[n,k],与 OPES 在线沉积的自加权数学不同,反正要自己写;(b) ZMQ Sidecar 进程模型嵌进 ABFE_IBS 管线是首版不必要的复杂度;(c) openmm-ES 保持零修改。自研内核(`opes_kernels.py`,纯 numpy:deposit/compress/KDE/grid_values)的**数值语义对齐 PLUMED OPES_METAD**,以 openmm-ES 的 PLUMED replay 测试方法做单元对照(import-only 用其 diagnostics;不可行即找用户)。om_sampling 的用途限于:离线帧 CV 评估(torch 图,import-only)与对照工具。

**决策 D4:snapshot registry 采用内容哈希 + 语义双身份。** `snapshot_registry.py`:manifest JSON(kernel 列表、σ、压缩态、归一化常数、B 表系数+格点、CV 定义与参数、相关 PROTOCOL_VERSION、env 指纹)+ sha256 + 原子写 + 只追加账本(仿 `lambda_path_versions.py` 的不可变账本 + 原子指针)。注:openmm-ES 禁 hash 身份是其仓库内决策(T7),不影响我们自己的 registry;跨仓库不强制统一身份。

### 2.5 V3 controller(本阶段只立骨架)

`controller.py` 只做只读诊断汇总与 fail-closed 判定,按研究稿 §6.3 优先级:λ 支持 → 构象交换 → 重加权/ESS → 最后才提议新 CV;任何"未收敛/需新坐标"必须如实输出。

---

## 3. 模块布局(全部新增,不塞进单体)

```text
IBS_OPES_v2_CONSTRUCTION.md      # 本文件
ibs_opes/
├── __init__.py                  # 包版本、OPES 协议常量
├── bias_injection.py            # with_residual_basis 式挂接封装;None ⇒ 字节恒等
├── opes_kernels.py              # kernel bank:deposit/压缩/KDE/grid_values(纯 numpy,PLUMED 对齐)
├── trainer.py                   # V1 训练循环(well-tempered on mixture;预算/步幅/起点策略)
├── conditional.py               # V2:per-k 加权 KDE、B_k(s)、gauge/offset 协同、support test
├── snapshot_registry.py         # manifest sha256 + 原子写 + 不可变账本 + 重启恢复
├── cv_eval.py                   # s(x) 适配:OpenMM 表达式 CV(主)、om_sampling 离线帧评估(辅,import-only)
├── cv_catalog.py                # CV 候选登记册:预验证 CV / 负对照 CV / 伪 CV 对照 / 候选与证据
├── diagnostics/
│   ├── state_support.py         # λ 支持(复用主线 ESS/top1%/两向支持,不重写)
│   ├── cv_sufficiency.py        # CV 充分性:起点分组覆盖、切换-慢特征联动、隐藏模式
│   ├── multistart.py            # 多起点一致性 vs 高预算参考、块 drift
│   └── reweighting.py           # target ESS、权重尾部、overlap 连通性
├── analysis.py                  # 生成势能量复算、augmented MBAR 适配、C(F−c) re-centering 修正
└── controller.py                # 判决器:四层证据 → verdict(A/B/C/D/undecidable)+ 动作建议(只读)
tests/ibs_opes/                  # pytest;默认 cpu_only 跑得动,needs_gpu 单列(遵守根 pytest.ini)
```

**挂接点(唯二允许改动的既有文件类)**:`ibs_engine.py`(factory 参数 + protocol bump + changelog,以及 **IBSSampler 边界读出处新增 CV 轨迹逐帧落盘**——keyword-only、默认关,没有它 CV 充分性诊断无数据)、`abfe_pipeline.py`/`runabfe.py`(config 项,默认关)。挂接一律 keyword-only、缺省=旧行为、`None` ⇒ 字节恒等。`docs/METHODS.md` 只做追加式表格行(merge 冲突面最小)。

---

## 4. Milestone 任务分解

### Milestone A — 可复用偏置基础设施(拆到任务级)

| # | 任务 | 交付 | 退出门槛 |
|---|---|---|---|
| A1 | `bias_injection.py` 挂接封装 | A_k≡1 注入 + None=恒等开关 | B=0 时 XML 与能量逐字节等于无偏 AIBS(照 `:6662-6678` 的回归法) |
| A2 | `opes_kernels.py` | deposit/压缩/KDE/grid_values | 解析双势阱上 B 表 vs 解析 bias;能量/力中心差分(含表端点、σ 极限、bias cap) |
| A3 | `snapshot_registry.py` | manifest + 账本 + 恢复 | 重启后 bias/能量位级或容差一致;哈希变更必留痕 |
| A4 | 退化单元测试(研究稿 §8.1) | pytest 全绿(cpu_only) | B=0→原 IBS/AIBS;K=1→单态+bias 重加权回无偏 target;B_k=B ⇒ V2=V1(浮点容差);offset gauge 变化 ⇒ 分布恒等 |
| A5 | `cv_eval.py` + D2 决策落地 | 1D 平滑水合 CV 表达式实现 | CV 值/梯度 vs 有限差分 vs openmm-ES torch 图(import-only 对照) |

### Milestone B — V1 端到端(拆到任务级)

| # | 任务 | 交付 | 退出门槛 |
|---|---|---|---|
| B0 | E0 toy:2D 双盆地 + 隐藏正交坐标解析模型 | 端到端流水线在 toy 上收敛到 known ΔF;隐藏坐标反例如实失败 | V1 在 state-dependent basins 上可运行、可重加权、可审计 |
| B1 | **SERT AMI 1Na w3–w4 复制**(v0.4 起首个验证体系) | 同 ABFE 哈密顿量的 w3、w4 窗口配置(λ_vdW 0.4→0,共 11 态),高档 r5 / 低档 r6 起点;体系构建参照 OuterUS `experiments/2026-11-12_fixed_lambda_w34/fixed_lambda.py`(调 ABFE_IBS `build_ibs_dual_system`,w4 System 与生产 sha256 相同;只读参考);路径走 config。N 的锚定方式待定(w4 到 λ=0,见文末未确认节第 4 条) | 无偏 M0 复现 ABFE 在 w3+w4 的两档差(r5 42.3 vs r6 8.7 kJ/mol)与高档偏干现象 |
| B2 | C mixture 先行 | 仅 center generator 挂 OPES:训练→冻结→生产→augmented MBAR | **首次得到增强采样后的完整 w3、w4 ΔF**;target state ESS≥20 且做阈值敏感性 |
| B3 | 扩展 C/L/R + 多起点 | 三 generator 各带冻结 bias;独立起点(高档 / 低档) | 干湿分界(SERT HREX 实测在 λ 0.24–0.16)两侧的水合与 ΔF 对照;多起点散布 vs 高预算参考相容 |
| B3b | 第二正对照:HSP90-25 w3 | 同 B1–B3 流程,同软核/Boresch/六态/起点 | λ=0.4/0.2 两端水合与整窗 ΔF;复现旧 w3 基线 |
| B4 | protocol/文档收口 | IBS_BIAS_PROTOCOL_VERSION bump(v34)+ changelog;METHODS.md 追加行 | 主线回归测试全绿;无偏路径字节恒等仍成立 |

### Milestone C/D/E(C/E 框架,D 拆到任务级)

- **C(条件偏置核心)**:per-k 加权 KDE(MBAR w[n,k])→ B_k(s) → gauge/offset 协同 → 预算核验 → E0 上 vs V1 严格对照(优于/不劣 + 能量力 MBAR 验证)→ HSP90-25 固定预算对照。
- **D(失效感知诊断与判决)**:

| # | 任务 | 交付 | 退出门槛 |
|---|---|---|---|
| D1 | CV 轨迹逐帧落盘挂接 | IBSSampler 边界读出处 keyword-only 新增 CV npy 落盘 + manifest 登记 | 未开启时字节恒等;开启后逐帧 s(x) 与能量账本对齐(帧数/步号一致) |
| D2 | `diagnostics/state_support.py` + `reweighting.py` | 包装主线既有 ESS/top1%/overlap 实现 | 与主线数字对拍一致(同一数据同值),不重写数学 |
| D3 | `diagnostics/cv_sufficiency.py` + `multistart.py` | 起点分组 s 分布、切换-慢特征联动、隐藏模式检测 | 合成数据上检出植入的隐藏模式;真 C 类反例复现"跃迁多仍锁死" |
| D4 | `controller.py` verdict + 判决账本 | 四层证据 → verdict JSON(只追加) | 缺任何一层证据 ⇒ `undecidable`,绝不输出"成功" |
| D5 | L1 干预实验协议 | 交换起点 ± CV 短跑的配对执行脚本 | E0 toy:无隐藏坐标判 `B_repairable`、植入隐藏坐标判 `C_insufficient_cv` |

- **E(benchmark 与论文)**:M0–M6 方法矩阵、matched-cost 总预算 C_total 核算、34 体系扩展前先明确开发/调参/留出集划分。

---

## 5. 实验起步顺序(对应研究稿 §13,落地到本分支)

> **体系可换注记(用户 2026-11-14)**:下列验证/基准体系(HSP90-25 w3、HSP90-29 w1、PWWP1-11 w3,及后续 34 体系扩展)均为研究稿候选,**最终以用户当期指定为准,可整体更换**;里程碑 B2–B4 与 D 的体系绑定随之平移,方法论、退出门槛与统计纪律不变。

1. A1–A5(纯单元,cpu_only 可跑大部分);
2. B0 toy 全链;
3. B1–B2 **SERT AMI w3–w4**,C mixture 单挂(v0.4:用户定 SERT 为首个验证体系);
4. B3 多起点扩展;B3b HSP90-25 w3 作第二正对照;
5. C/V2 先在 toy 与已知解析态上证明"条件比全局多拿到什么",再上真实体系;
6. D 用 HSP90-29 / PWWP1-11 检验 fail-closed(不做高维 kernel 轰炸);
7. 最后才横向对照(OPES_EXPANDED/OneOPES 边界)与 34 体系。

**预算规则**:沿用旧文 0.5/2/4/8 ns 分段层级作对照 + 10 ns 固定 λ OPES 为参照;三体系 × 3 独立起点先行;n=3 分辨不了 0.2 kcal/mol 的细微优势——演示成功≠群体结论(研究稿 §9.3)。

---

## 6. CV 全生命周期与判定体系(从哪来、怎么符合、怎么判、判完怎么办)

研究稿 §5 机制识别的工程落地。**原则:V1 只用预验证 CV(口袋水合数);"判断谁/换 CV"由诊断证据 + 物理干预实验驱动;自动 CV 搜索(含学习型 CV)是 Milestone D 之后的扩展,严禁一步跳到高维/学习型 CV。**

### 6.1 CV 从哪来(候选来源,登记进 `cv_catalog.py`)

| 来源 | 例子 | 登记状态 |
|---|---|---|
| 主 benchmark 沉淀的**正例** | HSP90-25 口袋平滑水合数(r_on/r_off = 0.325/0.375 nm,与 hard 0.35 nm 计数对照) | `prevalidated` |
| 主 benchmark 沉淀的**负例**(必须登记!它们就是 V3 的测试集) | HSP90-29 contact(驱动交换仍未解差异)、PWWP1-11 Gln47 χ1(多次跃迁仍起点依赖) | `negative_control` |
| 异常起点的构象差异分析 | water-site occupancy、配体 pose、残差扭转、domain motion(研究稿 §5.2) | `candidate` |
| GPU CV Atlas 候选库(只读 openmm-ES) | Atlas 十一族 ~194 候选,筛"能在本注入框架 1–2D 原生表达"的 | `atlas_candidate` |
| 学习型(tICA/VAMP/ML CV) | **只在多个手工候选失败后**引入;训练数据与统计验证分开,防"从 541 特征里挑最相关"的事后过拟合 | `data_driven`,默认禁用 |

每条登记:CV 定义(原子选择、开关函数参数、PBC)、维度、值域普查结果、验证状态、证据文件指针。**负例与正例同册同权重管理**——研究稿的三个反例系统(HSP90-29、PWWP1-11、以及 λ=0.4 残留异常)就是判定体系的验收集。

### 6.2 CV 的工程符合性(怎么"符合"表契约,`cv_eval.py` 四道关)

1. **可微**:s(x) 必须是 OpenMM 原生可微表达式(注入路径的力靠它传播);CV 值/梯度 vs 有限差分全过;
2. **PBC 语义**:周期 CV(扭转)与非周期 `Continuous1DFunction` 不兼容 → 周期 CV 必须先经 unwrap/以差值形式进表(与 openmm-ES N3"周期/非周期混轴拒绝"同款);V1 水合数天然非周期;
3. **值域契约**:用 M0 无偏轨迹普查 s 分布 → 表范围 = 分布支持 + margin;运行期越界 = MD 表无法表示该区域 → **fail-closed 停跑**(墙 + 8-ulp 内拉,沿 openmm-ES N1–N4 语义);**禁止静默 clamp**;
4. **可复算**:CV 定义(表达式串 + 原子索引 + 参数)哈希进 snapshot manifest;MBAR 复算用的 s(x_n) 逐帧落盘(CV 轨迹 npy,挂接 IBSSampler 边界读出,keyword-only 默认关)。

### 6.3 怎么判断"这个 CV 行不行"(四层证据,缺一不可)

| 层 | 输入 | 通过条件 | 失败含义 |
|---|---|---|---|
| **L1 机制(金标准)** | 干预实验:同一物理 Hamiltonian、交换起点、± CV 偏置短跑;看干预后**无偏** window ΔF 是否改变 | 干预能改变后续无偏 ΔF ⇒ CV 推得动缺失盆地 | 推不动 ⇒ B/C 存疑 |
| **L2 覆盖** | 起点分组的 s 分布;CV 切换事件发生时其它慢特征(水合/接触/rotamer/局部水位点)是否仍锁死在起点身份 | 各起点 s 分布重合,且慢特征随 CV 交换 | CV 跃迁多但特征锁死 ⇒ **C 类(隐藏模式)** |
| **L3 收敛** | 多起点 window ΔF 散布、块 drift | 散布 CI 与独立高预算参考相容 | 不相容 ⇒ 未通过 |
| **L4 重加权** | target ESS、权重尾部、overlap 连通性 | 每个物理态 ESS ≥ 20 且阈值敏感性核过 | 看似采样好但物理 target 不受支持 ⇒ 未通过 |

**判决枚举(verdict,`controller.py` 输出)**:
- `B_repairable` —— CV 对症,偏置可修;
- `C_insufficient_cv` —— 隐藏慢变量,需换/加 CV;
- `A_lambda_support` —— λ 支持问题,调 IBS 而非 CV;
- `D_unclassified` —— 尚未分类;
- `undecidable` —— 证据不足,**如实上报,不输出 ΔG(fail-closed)**。

每个 verdict 附:证据文件指针、阈值版本、所用 CV 登记条目。判决账本只追加(仿 `lambda_path_versions.py` 不可变账本 + 原子指针)。

**三条纪律(研究稿既有反例直接成文)**:
- "CV 跃迁次数多"不是成功证据(HSP90-29 contact、PWWP1-11 Gln47 的教训);
- 2D FES 局部稳定不是整体收敛证据;
- CV 有效性以 L1 物理干预为准,不以相关系数 r 为准。

### 6.4 判完怎么办(判决 → 动作映射,固定顺序不许跳)

1. L4/L1 显示 λ target 支持不全 → 调 IBS offsets/tilts/segment placement,**不动 CV**;
2. L2 显示起点构象不交换 → 跑 L1 干预实验,定 CV 能否推动缺失盆地;
3. L3/L4 不足 → 追加独立冻结 bias segment(新 snapshot 新 segment,绝不改旧帧的产生时 Hamiltonian);
4. 以上都过但异常仍在 → 才提议新 CV/升维,提案必须附 L1 干预证据;
5. 全部不满足 → `undecidable`,输出"未收敛/需新坐标"。

### 6.5 与现有代码的对接

- 诊断输入:主线已落盘的能量账本(`sampling_states`、`residual_basis_history`)+ **新增** CV 轨迹落盘(D1 任务);
- λ 支持复用主线既有实现(`_ess_from_log_weights`、`_top1pct_weight_by_empirical_cdf`、`join_lambda_two_sided_support`),诊断模块做包装与对拍,不重写数学;
- controller 只读:消费诊断输出,不改任何采样状态;第一版 verdict 由人执行动作,自动执行是后续扩展。

---

## 7. 风险登记簿

| 风险 | 影响 | 对策 |
|---|---|---|
| openmm-ES 适配诱惑(改它最省事) | 违反红线 1 | **发现即停,立即找用户**;替代方案先在本文档登记再讨论 |
| openmm-torch 等依赖缺失 | 渲染路线受阻 | D2 首选纯 OpenMM 表达式;需装包即触发红线 4 |
| CV 32 预算 | V2 大窗口装不下 | V2 限小窗;超预算=主线扩展,单独评审 |
| 表样条 vs kernel 截断 | 重加权系统差 | 冻结表=能量定义;表版本进 manifest;偏差记录(O-V4 ≤0.016 kJ/mol 量级) |
| review1 的 re-centering 问题 | MBAR 系统偏差 | 本分支分析路径按 C(F−c) 实现;主线无偏路径行为不变,回归测试守住 |
| MBAR σ 低估重复散布(~4×,review1) | 结论虚稳 | 成套报告:多起点 ΔF 散布 + 块 drift + target ESS,不单看 MBAR σ |
| 巨型单体 rebase 冲突 | 合回 dev 受阻 | 新代码全部隔离在 ibs_opes/;挂接点 keyword-only 最小化;定期同步 dev |
| fp32 ABI(molink)/平台精度 | 未来 GPU 内核路线 | V1/V2 表路径不涉;进原生内核阶段时单独立项 |
| PLUMED 仅 181 节点 | 对照测试受限 | PLUMED 对照标记为可选/needs_gpu-类,CI 不依赖 |
| CV 事后挑选过拟合(541 特征挑最相关) | 假阳性 CV、结论不可重复 | cv_catalog 登记 + 留出起点验证;学习型 CV 默认禁用;负例同册管理当验收集 |
| CV 越界被静默 clamp | 表外区域偏置错 → 重加权系统性错 | fail-closed 停跑 + 墙 + 8-ulp 内拉(N1 语义);禁止 clamp |
| CV 轨迹未落盘(D1 未开) | CV 充分性诊断无数据,判决无据 | D1 未开启时 controller 直接输出 `undecidable`,不给"成功" |
| `SnapshotRegistry.load()` 要求重算表逐位相等 | 跨指令集机器加载快照抛错(实测 180 vs 181:37/3001 节点差,最大 1.8e-15 kJ/mol,`experiments/2026-11-14_milestoneA_closure/RESULTS.md`) | 用户 2026-11-14:"啊 这个问题不大。。。";代码未改,跨机器使用时再处理 |
| 以配体为锚的 N 在 λ_vdW→0 失效 | 幽灵配体只受 Boresch 约束会漂,探针测的不是空腔水合(`ABFE_IBS/ABFE_IBS/abfe_pipeline.py:7144-7149`) | 低 λ 端若要偏置 N,锚定方式待用户定(见文末未确认节) |
| PLUMED 力 ≠ −dV/ds(O-V2) | 与 PLUMED 直接对比时动力学不同 | 本项目注入路径力来自冻结表(−∇V_table),自洽;对比实验显式声明口径 |

## 未确认(Claude 推断,2026-11-14;未经用户说"加",接手者不得按此开工)

1. **先做固定 λ 的盆数诊断,再训练 V1/V2。** 在若干关键 λ 点上沿 N 做固定 λ OPES(多起点),回答沿 N 有几个盆、偏好在哪个 λ 翻转、有无正交盆(多起点不一致);用结果决定 V2 部署窗口与 B_k(N) 初值。现行 B0→B2 没有这一步。依据:§1.2;用户"几个盆的问题是 opes来解答的"。
2. **部署规则按窗口分三段**:干湿翻转所在窗口 → 条件偏置 B_k(N)(V2 主战场);低 λ 端(平衡态全湿、但从干起点回水慢,SERT 实测 1–5 ns)→ 只需回水,全局偏置或湿起点即可,但 N 要换成蛋白锚定;高 λ 端 → 不偏置 N。翻转窗口不写死(HSP90-25 在 0.4–0.2 之间,SERT 在 0.24–0.16 之间),由第 1 条的诊断定位。
3. **用 π_k(x) 估计逐态构象分布(用户的 V2 路线)的数学边界**:单个冻结的无偏 IBS generator 内,p_k(x) = π_k(x)·p_mix(x)/⟨π_k⟩_mix 精确成立;加了全局偏置(V1,A_k≡1)后 π_k 逐点不变,p_k(x) ∝ π_k(x)·p_mix^B(x)·e^{βB(s)};跨多个 generator 合并时需按研究稿 §4.1 用 MBAR 权重。任何重加权都造不出未采到的盆(§1.2 末行),所以 π_k 估计需要以 OPES 采到的数据为输入。
4. **以配体为锚的 N 只适用于配体仍有 LJ 的 λ 段**;延伸到 λ→0 需要蛋白锚定口袋 N(SERT λ=0 实验即用此法),其 OPES 可用性未测。
5. **0.4–0.2 之外仍有慢成分**:SERT 两档差中 w2 约 12.9 kJ/mol 机制未明;HSP90-25 λ=0.4 rep3_w3 残留偏离无水合对应。这些是 C/D 类,OPES 加水不解决,归 §6 判定体系。

6. **成本("损耗小")**:结构上 IBS–OPES 一条轨迹、K 个态在同一次力计算里 LSE;HREX 需 K 个副本 + K×K 能量矩阵交换。实测:SERT w3–w4 HREX 11 副本于一张 4090,10.4–10.9 s/周期(1 ps),每副本 2 ns 约 5.8 h,且每副本只走通 1 次、w3 逐块仍在降(`OuterUS/experiments/2026-11-13_hrex_w34/RESULTS.md`)。尚无同口径的 IBS–OPES 速度;比较须按研究稿 §8.3 计入训练成本 C_training 与偏置带来的 ESS 损失(OuterUS toy:残差开启后 ESS 约 41% → 27%),并以"达到同一参考精度的总 GPU 小时"为准。结构性优势成立,幅度待 B2 后与 HREX 同精度对照。
7. **f_k 与热力学自由能**(主线约定 X_k = … − f_k):纯 IBS 中 P(k) ∝ e^{β(f_k − F_k)},以均匀占据为目标时收敛到 f_k = F_k + 常数(目标占据 w_k 非均匀时多 kT·ln w_k)。V1(A_k≡1,同一 B(s))下收敛到 F_k^B = F_k − kT·ln⟨e^{−βB(s)}⟩_k,用 f_k 差读 ΔF 会多出 kT·ln[⟨e^{−βB}⟩_j/⟨e^{−βB}⟩_k],仅当各态 N 分布相同时为零(SERT w3–w4 恰好不同)。V2 另有 B_k 加性常数与 f_k 的 gauge 纠缠(研究稿 §3.3-1),须先统一规范。修正项可用同一批帧按 π_k / ρ_k 加权对冻结 B 求平均得到,与用户的 π_k 路线共用权重;f_k + 修正项作在线估计与交叉检查,报告值以 augmented MBAR 为准。主线 f_k 的更新规则与目标占据未核对 `ibs_engine`。
8. **只重跑出问题的窗口,与原 ABFE 其余窗口拼接**(研究稿 §4.3:相邻窗口可分别重建后相加)。条件:① 重跑窗口的端点态与相邻窗口逐位相同(软核、Boresch、c_k;SERT 先例:w4 System sha256 与生产相同);② 未重跑的窗口本身无问题(SERT AMI w2 约 12.9 kJ/mol 机制未明,拼接不修它);③ 哪些窗口重跑按窗口诊断(`stage2_vanishing.json` 的 `per_window` ΔG + 逐窗口水合数,`OuterUS/experiments/2026-11-09_stage2_water`)。总误差为各窗口之和;沿用的旧窗口 MBAR σ 会低估重复散布(review1 约 4×),报告用多起点 / 重复散布。重跑窗口带偏置,用 f_k 读数须加第 7 条修正项或用 MBAR。
9. **按盆分解窗口 ΔF(看能量落在哪个盆)**:对窗口内态 j、k 与任一盆 b(干 / 湿),恒有 ΔF_jk = ΔF_jk^(b) + kT·ln[P_k(b)/P_j(b)]。轨迹困在干盆时 P(干) 在各态都采成 1,第二项消失,报告的只是 ΔF^(干)(SERT 高档 w3+w4 的 42.3 kJ/mol 很可能是这个量;HREX 让水在各态间重新分配后为 9–12)。加 OPES 后各态 P_k(干/湿) 可由重加权估计,从而分解出盆占比项。前提:① 逐帧 N 落盘(§4 D1 任务,目前未实现,应提前到 B1 之前);② 只能分解 N 方向上的盆,正交盆仍靠多起点暴露。

10. **V2 注入主线的接口(设计,未实现)**:主线 `IBSBiasForce.with_residual_basis` 只有一个共享残差 CV `exp025_residual_basis` + 逐态系数 A_k(`ibs_engine.py:6880` `_state_expr`),即 B_k(s) = A_k·φ(s),秩 1,装不下 V2 的逐态任意 B_k(s)。在 ibs_opes 内事后改 Group-1 表达式会被 `validate_wiring`(`:6994`,expected_cv_names `:7008`)判为 unexpected,且是字符串手术,不取。建议在 `ibs_engine.py`(§3 允许的挂接点)加 keyword-only、缺省 None ⇒ 字节恒等的**多基残差**:X_k = cv_k_int (+ cv_k_rest) + Σ_a A_ka·(φ_a(s) − U_off,a) − f_k,φ_a 为 M 个基 CV(每个一张冻结表),A 为 K×M 系数矩阵。对角 V2 = M=K、A=I;现有单残差 = M=1;各态差异低秩时 CV 更省(toy 中各态只差倾斜:B_k = 公共项 + τ_k·x,秩 2,2 个 CV 而非 6 个)。CV 预算 = cvs_per_state·K + M ≤ 32;须 bump `IBS_BIAS_PROTOCOL_VERSION` 并照 `:6662-6678` 做 XML-diff 回归。`conditional.py` 产出的 K 张表可直接作对角输入;低秩分解(对 B 矩阵做 SVD 截断,截断误差逐态报告)另写。
11. **`conditional.py` 的 gauge 选择**:C_k = kT·ln⟨e^{−βB̃_k}⟩_k ⇒ ⟨e^{−βB_k}⟩_k = 1 ⇒ F_k^{B_k} = F_k,原 f_k 照用、λ 占比不变、f_k 仍可直接读作自由能(第 7 条修正项在此规范下为零,至估计误差)。代价:C_k 由同一批帧估计,有统计误差;采样没覆盖的盆不进入估计。

12. **stage2(V2)的执行路线**(用户"可以试试"):照主线 IBS 的 converge-then-freeze(`docs/METHODS.md:37-39`:预热在线收敛偏置后冻结 f_k,production 固定偏置,MBAR 对冻结 f_k 无偏)——V2 在线预热中 f_k 与 B_k(s) 同时学,收敛后冻结,固定 G^(2) 生产,augmented MBAR。stage1 的在线数据当预热起点(近似权重只用于训练 B_k,不进最终估计)。不插单独的冻结 V1 生产段(与研究稿 §6.2"训练输入 frozen data D_r"不同,按用户当期指令)。在 gauge ⟨e^{−βB_k}⟩_k = 1 下,f_k 学 F_k(IBS 原样)、B_k 学各态 p_k(OPES 原样)互不补偿:λ 边际不变,条件化只发生在各 λ 态内部("V2 采的是构象")。预热期仍须监视 λ 占比(在线 f_k 与慢构象反馈是 AIBS 论文的塌缩机制)。
13. **V2 力已实现(独立 runner 用)**:`ibs_opes/v2_force.py`,一个 CustomCVForce:K 个 cv_k_int + 一个共享 s(x) CV(只算一次)+ K 张 Continuous1DFunction 表,CV 数 K+1。比第 10 条的"多基残差"更省(s 只算一次,表数不占 CV)。回归:表全 None ≡ 主线无偏 IBS、表全同 ≡ 主线 V1(能量、力 ≤1e-9),`tests/ibs_opes/test_v2_force.py` 4/4 通过(`experiments/2026-11-17_v2_force/pytest_v2_force.log`)。并入主线时宜按此结构加挂接点。

14. **(λ, CV) 双重混合(PBMetaD 式,试验)**:G = −kT ln Σ_k Σ_i (1/N)·exp{−β[cv_k + B_{k,i}(s_i) − f_k]}(`ibs_opes/online_v2_multi.py`,N=1 ≡ V2;测试 3/3)。CV 方向的 LSE 与 openmm-ES PBMetaD(`docs/design_pbmetad.md` §2.1)同构;学习规则是逐 CV 的 MBAR 加权 KDE、gauge 每对 (k,i) 各自 ⟨e^{−βB_{k,i}}⟩_k = 1(Claude 的选择,不是 PBMetaD 原版的在线沉积)。隐坐标 toy:v2x(只偏置 x)x 跨盆 82 次而 y 0 次,F_k 偏 8.5 kJ/mol ≈ 10 个块标准误("自信地错",C 类签名);v2xy y 跨盆 23 次,F_k 误差 1.45 kJ/mol(块标准误内),y 盆占比与精确值吻合;代价是块标准误变大(`experiments/2026-11-18_v2_hidden_toy/RESULTS.md`)。只能覆盖**列进候选**的隐变量。

---

## 8. 变更记录

- v0.1(2026-11-14):初稿。基线 dev@84377bc;确定 D0–D4;红线含用户 2026-11-14 明令(openmm-ES 只读、适配即问)。
- v0.1a(2026-11-14):按用户反馈,§5 加"体系可换注记"——最终验证体系以用户当期指定为准,可整体更换。
- v0.2(2026-11-14):按用户指出补缺口——新增 §6"CV 全生命周期与判定体系"(候选来源登记册、工程符合性四道关、四层判定证据与 verdict 枚举、判决→动作映射);模块布局增 cv_catalog + diagnostics/ 四模块;Milestone D 拆为 D1–D5 任务;风险登记簿增 4 行(CV 过拟合/越界 clamp/轨迹未落盘/PLUMED 力口径)。
- v0.2a(2026-11-14,修 bug,用户:"可以 先修bug 再说"):`ibs_opes/cv_eval.py` 水合 CV 开关函数改为与 openmm-ES `cv/reference.py` hydration 分支逐式一致——t = clip((r²−r_on²)/(r_off²−r_on²)),q = 1−S = t³(10−15t+6t²)。旧实现漏 "1 −"(方向反)且按 r 插值,在 r_on、r_off 各有一次 1→0 跳变。`definition_payload()` 增 `switch` 字段(新旧形式身份不同)。测试增:单对扫描方向/单调/连续、与 openmm-ES reference 逐值对拍(含 PBC)、壳层内 FD;新测试对旧实现 4 项失败。旧文件留档 `experiments/2026-11-14_cv_eval_switch_fix/`。
- v0.2b(2026-11-14,Milestone A 收口,用户:"好的 整起来"):① `bias_injection.V1WindowBiasCoordinator`:主线在两次工厂调用之间报错后,下一窗口覆盖未消费的暂存表并给 RuntimeWarning(原为抛错,会盖住主线原始错误);② `window_key` 改为 λ 8 位小数量化,`snapshot_registry.canonical_window_key` 复用它(原内存查表用精确浮点,与持久化键口径不一);③ 新增 `tests/ibs_opes/test_degenerate_limits.py`(A4:offset gauge 平移 ⇒ 能量常数平移、力不变;K=1 生成势 = 态能量 + B − U_off,网格积分重加权回无偏 target);④ §2.3 D2 的 CV 原子集合文字更正为配体重原子。改前文件留档 `experiments/2026-11-14_milestoneA_closure/orig/`。
- v0.3(2026-11-14,用户:"所以 总而言之 我们要把施工文档等乱七八糟  改一改"):红线 4 加环境事实更正(openmm_dev 有 openmm-torch;路线待定);§1 表加 OuterUS(背景参考)与环境行;新增 §1.1 用户原话、§1.2 已有实验证据(N 偏好随 λ 翻转);风险登记簿加 2 行(load 逐位检查、配体锚 N 在 λ→0 失效);新增文末"未确认(Claude 推断)"节 5 条。研究设计稿未改。改前留档 `experiments/2026-11-14_milestoneA_closure/orig/IBS_OPES_v2_CONSTRUCTION.pre_v0.3.md`。
- v0.4(2026-11-14,用户:"是的。。。"):首个验证体系由 HSP90-25 w3 改为 SERT AMI 1Na w3–w4(λ_vdW 0.4→0,11 态);§4 B1–B3 改绑 SERT,新增 B3b(HSP90-25 w3 第二正对照);§5 第 3、4 步同步。与研究稿 §0/§13"最先运行 HSP90-25"不同,按本文件头部裁决顺序以用户当期指令为准;研究稿未改。改前留档 `experiments/2026-11-14_milestoneA_closure/orig/IBS_OPES_v2_CONSTRUCTION.pre_v0.4.md`。
- v0.5(2026-11-14,用户:"总之 这些逻辑 先给落盘"):§1.1 加 5 句用户原话;未确认节加第 6–9 条(成本对照口径、f_k 与自由能及偏置修正、只重跑问题窗口的拼接条件、按盆分解窗口 ΔF 与 D1 落盘前置)。正文 Milestone 未改。改前留档 `experiments/2026-11-14_milestoneA_closure/orig/IBS_OPES_v2_CONSTRUCTION.pre_v0.5.md`。
- v0.6(2026-11-17,用户:"你 整理整理 代码负责继续开发啊"):新增 `ibs_opes/conditional.py`(Milestone C 第一项:π_k / 一般生成势权重 → 逐态加权 KDE → well-tempered B_k(s) → gauge)与 `tests/ibs_opes/test_conditional.py`(1D toy,6 态干湿偏好翻转);测试 2026-11-17 20:16 通过 6/6(首轮 3 项失败均为测试断言写错:空比较区域、无依据的 1.5 倍阈值、越界用例前提错;已按精确上界 / 统计判据更正,未改模块);toy 结果见 `experiments/2026-11-17_conditional_toy/RESULTS.md`。§1.2 加 11-17 交接冲突的待确认标记;未确认节加第 10 条(V2 多基残差注入接口设计)、第 11 条(gauge 选择)。改前留档 `experiments/2026-11-14_milestoneA_closure/orig/IBS_OPES_v2_CONSTRUCTION.pre_v0.6.md`。
- v0.7(2026-11-17):§1.1 加 3 句用户原话;未确认节加第 12 条(stage2 = V2 在线预热 → 冻结 → 生产,照主线 converge-then-freeze)、第 13 条(V2 力实现与回归);新增 `ibs_opes/v2_force.py`、`tests/ibs_opes/test_v2_force.py`。stage1 数据上的 π_k·e^{βV_最终} 权重(`experiments/2026-11-17_sert_conditional_pk/`)按研究稿 §4.1 只算探索性近似。改前留档 `.../orig/IBS_OPES_v2_CONSTRUCTION.pre_v0.7.md`。
- v0.8(2026-11-17,用户:"可以 继续写。。。。（ 总之 把这个东西打通"):新增 `ibs_opes/online_v2.py`(在线学习器:每 batch 为短冻结生成势,全历史 MBAR → f_k 阻尼 0.10 + B_k)、`ibs_opes/online_v2_runner.py`(OpenMM 驱动,逐 batch G^(2) 复算核对,checkpoint 续跑)、`ibs_opes/toy_v2.py`(E0 一维 toy)、`tests/ibs_opes/test_online_v2.py`(4/4:样条 ≡ OpenMM 表、MBAR 解析对照、端到端写回 Context、续跑逐位一致)。toy 上 stage2 打通:V2 生产 F_k 最大误差 0.93 kJ/mol(≈1.3 块标准误)、λ 占比近均匀、干湿跨越 91 次;同预算纯在线 IBS 误差 6.4 kJ/mol、跨越 1 次(`experiments/2026-11-17_online_v2/RESULTS.md`)。
- v0.9(2026-11-18):§1.1 加 2 句用户原话;未确认节加第 14 条((λ,CV) 双重混合与隐坐标 toy);新增 `ibs_opes/online_v2_multi.py`、`ibs_opes/toy_v2_hidden.py`、`tests/ibs_opes/test_online_v2_multi.py`。改前留档 `.../orig/IBS_OPES_v2_CONSTRUCTION.pre_v0.9.md`。
- v0.10(2026-11-18,用户:"你现在无聊就开始验证toy"):新增 `ibs_opes/frozen_v2.py`(冻结 → 生产 → 单一冻结生成势精确估计,chunk checkpoint 续跑)、`tests/ibs_opes/test_frozen_v2.py`(3/3)、`experiments/2026-11-17_sert_v2/sert_v2_frozen.py`(SERT 冻结生产,未运行)。toy:模块路径与 11-17 内联生产逐位一致,F_k 最大误差 0.75 kJ/mol ≈ 1.2 块标准误(`experiments/2026-11-18_frozen_v2/RESULTS.md`)。

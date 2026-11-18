# 交接:stage2(V2 逐态条件偏置)打通与 SERT 首轮(2026-11-17)

## 必读(开工前全部读完)

| 文件 | 为什么要读 |
|---|---|
| `CLAUDE.md` | 设计稿路径、环境(openmm_dev 生产环境)、用户逐字决定 |
| `IBS_OPES_v2_Research_Design.md` | 研究设计稿(V1/V2 数学、§4 训练与估计分离、§6.2 V2 训练) |
| `IBS_OPES_v2_CONSTRUCTION.md` | 施工文档 v0.8:§1.1 用户原话、§1.2 证据与 11-17 待确认标记、文末"未确认"节第 1–13 条、§8 变更记录 |
| `experiments/2026-11-17_online_v2/RESULTS.md` | toy 上 stage2 打通的数字(V2 vs 纯在线 IBS) |
| `experiments/2026-11-17_sert_conditional_pk/RESULTS.md` + `production_vs_opes_occupancy.log` | stage1(对面在线全局 OPES)的 λ 占比塌缩、生产对比生产的结论 |
| `experiments/2026-11-17_sert_v2/sert_v2.py` 文档串 | SERT stage2 runner 的体系与参数 |

## 用户原话(11-17,逐字,节选;全量见 CLAUDE.md)

- "oooi 我们stage2 是叫做 V2:逐态条件偏置"
- "理论上 我觉得  整个IBS-OPES 是一个在线项目  emmm  这个玩意儿我们会看ibs一眼？"
- "可以试试   对 但是 我们的  opes 不是和ibs 是垂直的俩东西吗 本质上 v2 采的叫做构象？"
- "可以 继续写。。。。（ 总之 把这个东西打通"
- "冒烟过了 我丢pbs 行不行"

## 现状

- 代码(`ibs_opes/`):`conditional.py`(π_k / MBAR 权重 → 逐态 KDE → B_k,gauge ⟨e^{−βB_k}⟩_k=1)、`v2_force.py`(V2 生成势,K+1 个 CV)、`online_v2.py`(在线学习器:每 batch 是短冻结生成势,全历史 MBAR → f_k 阻尼 0.10 + B_k;增量缓存)、`online_v2_runner.py`(OpenMM 驱动,逐 batch 能量复算核对,checkpoint 续跑)、`toy_v2.py`。测试 `tests/ibs_opes/test_{conditional,v2_force,online_v2}.py` 全过(6 + 4 + 5)。
- toy:V2 生产 F_k 最大误差 0.75 kJ/mol、λ 占比近均匀;纯在线 IBS 6.4 kJ/mol、生产段只跨盆 1 次。
- SERT 冒烟(181,2080 Ti,rep5 w3,2 batch × 10 帧 × 200 步):通过;OpenMM G^(2) 与 numpy 复算差 0.0;约 114 步/s。之后学习器改了两处(更新起点 200 帧、MBAR 增量缓存),由单元测试与 toy 重跑覆盖,OpenMM 路径未改。

## 计算台账(2026-11-19 00:11 更新;日志要在 fulda 或 180 上读,181 有 6 h NFS 属性缓存)

| 条 | 预热(20 ns) | 冻结生产(4 ns) |
|---|---|---|
| rep5_w2 | 完成(fulda,11-18 08:56) | 完成(fulda,13:17):F_k − F_0 末端 11.55 ± 1.29 kJ/mol,但冻结的 f_k 末端是 19.95,不一致(见未确认) |
| rep7_w2 | 完成(yayoi43,16:04) | 完成(yayoi43,19:40) |
| rep5_w3、rep6_w2 | 完成(yayoi06,22:44) | 未交;checkpoint 写于 3090 |
| rep6_w3 | 完成(yayoi03,21:42) | `pbs_yayoi42.zsh`(4080 Super)已给用户;3090 checkpoint 能否在 4080 Super 读入未知,**是否已 qsub、是否读入成功未核实** |
| rep7_w3 | 完成(yayoi03,23:27) | 未交(`pbs_yayoi03.zsh` 已生成但 yayoi03 被占,未交) |
| rep1_w2 / rep1_w3 / rep2_w2 / rep2_w3 / rep3_w2 / rep3_w3 | 在跑:168 / 199 / 217 / 196 / 114 / 173 of 400(yayoi04、yayoi10、yayoi36、yayoi43) | 未开始 |

- 生成脚本:`$PY experiments/2026-11-17_sert_v2/make_pbs.py <host:ngpus:ncpus:mem> 20 <链> …`,链 = `rep:win`(预热)或 `rep:win:frozen`(冻结生产),`+` 串联同卡顺序执行。
- 重 qsub / 重跑同一条命令 = 续跑。fulda 进程 PID 记在 `experiments/2026-11-17_sert_v2/pids_fulda.txt`。

## 待用户定

1. 施工文档 §1.2 的 11-17 待确认标记:SERT 窗口(w3–w4 还是 w2+w3)、HREX 数值是否标"已撤回"。
2. "未确认"节第 1–13 条哪些升正文。
3. commit 草稿已写(2026-11-19,`.commit_drafts/`,按逻辑分 6 份),由用户执行。
4. nw 用 CustomCompoundBondForce 实现,比 openmm-ES torch 版约慢一倍;openmm_dev 里有 openmm-torch,是否改走 TorchForce 由用户定。

## 未确认(Claude 推断)

- 在线学习早期(帧少)f_k 估计噪声大,`min_frames_for_update=200` 只是推迟起点,没有主线 TMBAR 那套可信度判断;SERT 上 f_k 是否稳定要看 run.log 的 f 轨迹与 ESS。
- SERT 上 B_k 的带宽 1.0、barrier 20 kJ/mol 沿用 stage1 的 OPES 参数,未针对 V2 调过。
- rep5_w2 冻结 f_k(末端 19.95)与冻结生产估计的 F(末端 11.55)差约 8.4 kJ/mol;生产段 λ0.6 端 ESS 只有 207。推测预热期间口袋在回水(nw 从 3–9 涨到 6–15),全历史 MBAR 混进了早期偏干的数据,预热未稳定;未核实。冻结生产的估计尚未加逐态 LRC c_k,不能直接与 ABFE 窗口 ΔG(r5 w2 = 29.1)比。

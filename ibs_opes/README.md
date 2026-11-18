# ibs_opes:IBS–OPES / CIBS–OPES 新增代码(opes 分支)

设计依据:`IBS_OPES_v2_Research_Design.md`(研究稿)、`IBS_OPES_v2_CONSTRUCTION.md`(施工文档)。
与主线的关系:只 import 主线(`ibs_engine` 等),不改主线文件;环境 openmm_dev。
测试:`$PY -m pytest tests/ibs_opes -q`(全部 cpu_only)。

## 模块

| 模块 | 作用 | 测试 |
|---|---|---|
| `bias_injection.py` | 冻结 1D 偏置表(`FrozenBiasTable`);V1 经主线 `IBSBiasForce.with_residual_basis` 注入;窗口键(λ 8 位小数) | `test_bias_injection.py`、`test_degenerate_limits.py` |
| `opes_kernels.py` | PLUMED 语义的 1D OPES kernel bank(deposit/压缩/grid_values) | `test_opes_kernels.py` |
| `snapshot_registry.py` | 冻结偏置快照账本(内容寻址、只追加、原子指针) | `test_snapshot_registry.py` |
| `cv_eval.py` | 口袋水合数 CV(OpenMM CustomCompoundBondForce,与 openmm-ES `hydration` 同式) | `test_cv_eval.py` |
| `conditional.py` | V2 偏置构造:逐态权重(π_k / MBAR)→ 加权 KDE p_k(s) → well-tempered B_k(s) + gauge ⟨e^{−βB_k}⟩_k = 1 | `test_conditional.py` |
| `v2_force.py` | V2 生成势的 OpenMM 力:K 个 cv_k_int + 一个 s(x) + K 张 B_k 表,LSE 与主线同形 | `test_v2_force.py` |
| `online_v2.py` | 在线预热学习器:每 batch 是短冻结生成势,全历史 MBAR → f_k(阻尼 0.10)+ B_k;增量缓存;checkpoint | `test_online_v2.py` |
| `online_v2_runner.py` | 在线预热的 OpenMM 驱动(逐 batch 能量复算核对、续跑) | `test_online_v2.py` |
| `frozen_v2.py` | 冻结生产:从预热 checkpoint 冻结 f_k、B_k → 固定生成势生产 → 精确重加权估计 | `test_frozen_v2.py` |
| `online_v2_multi.py` | 试验:(λ, CV) 双重混合(每个 λ 态内部再按候选 CV 做 PBMetaD 式 LSE) | `test_online_v2_multi.py` |
| `toy_v2.py` / `toy_v2_hidden.py` | E0 toy(一维;二维含隐坐标),精确参考值 | 被上面的测试与实验使用 |

## 数据流(stage2 = V2)

```
在线预热(online_v2 + online_v2_runner)  →  冻结(frozen_v2.freeze)  →  生产(frozen_v2.run_frozen)  →  估计(frozen_v2.estimate)
```

SERT 上的运行脚本与结果在 `experiments/2026-11-17_sert_v2/`(`experiments/` 不进 git)。

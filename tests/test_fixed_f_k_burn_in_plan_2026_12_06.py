"""#147 / ACCURACY-1003 A3：固定 f_k burn-in 的步长与分块。

① 分块：最后一块只跑剩余步数，0 步跳过，负值报错（原先 7000 → 10000、0 → 5000）。
② 步长：burn-in 前显式设 FIXED_F_K_BURN_IN_DT_PS（新开与 resume 同一时长），
   并把 requested / actual / dt 记进诊断。
"""
import inspect

import pytest

import ibs_engine as ie


@pytest.mark.parametrize("total,block,expect", [
    (25000, 5000, [5000] * 5),        # 默认：逐字不变
    (7000, 5000, [5000, 2000]),
    (1000, 5000, [1000]),
    (0, 5000, []),
])
def test_block_plan_runs_exactly_the_requested_steps(total, block, expect):
    plan = ie.fixed_f_k_burn_in_block_plan(total, block)
    assert plan == expect and sum(plan) == total


@pytest.mark.parametrize("total,block", [(-1, 5000), (100, 0)])
def test_block_plan_rejects_negative_or_empty_blocks(total, block):
    with pytest.raises(ValueError):
        ie.fixed_f_k_burn_in_block_plan(total, block)


def test_burn_in_dt_keeps_the_fresh_window_duration():
    """新开窗口原来就是爬坡留下的 1 fs：显式常数必须等于它，论文那批 run 的时长不变。"""
    assert ie.FIXED_F_K_BURN_IN_DT_PS == 0.001
    src = inspect.getsource(ie)
    assert 'sim.integrator.setStepSize(0.001 * unit.picoseconds)\n\n                sim.context.setParameter(f"{self.prefix}_bias_scale", 0.0)' in src


def test_burn_in_sets_its_dt_and_records_it():
    src = inspect.getsource(ie.IBSWindowManagerDualLambda.run_all_windows)
    i = src.index("fixed_f_k_burn_in_block_plan(")
    j = src.index("fixed_f_k_burn_in_diag = {", i)
    body = src[i:j]
    assert "sim.integrator.setStepSize(FIXED_F_K_BURN_IN_DT_PS * unit.picoseconds)" in body
    assert body.index("setStepSize(FIXED_F_K_BURN_IN_DT_PS") < body.index("guarded_step(")
    diag = src[j:j + 900]
    for key in ('"requested_steps"', '"actual_steps"', '"dt_ps"', '"actual_time_ps"'):
        assert key in diag

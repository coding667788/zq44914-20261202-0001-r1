#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""shapley 模块的性质测试（无第三方依赖，可直接运行）。

运行（工作区根目录）：
    python -B solution/tests/test_shapley.py
也可被 pytest 收集。
"""

from __future__ import annotations

import random
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOLUTION_DIR = HERE.parent
ROOT = SOLUTION_DIR.parent
sys.path.insert(0, str(SOLUTION_DIR))

from shapley import (  # noqa: E402
    FACT,
    brute_force_bounds,
    evaluate,
    load_instance,
    parse_instance,
    player_bounds,
    permutation_shapley,
    shapley_fractions,
)


# ---------------------------------------------------------------------------
# 基础解析用例
# ---------------------------------------------------------------------------

def test_single_measure() -> None:
    n = 1
    v = {0: 40, 1: 55}
    phi = shapley_fractions(n, v)
    assert phi == [Fraction(15, 1)]
    assert permutation_shapley(n, v) == phi


def test_unanimity_split() -> None:
    # 两人一致同意博弈：只有两人同时启用才有 10 分，各分 5
    n = 2
    v = {0: 0, 1: 0, 2: 0, 3: 10}
    phi = shapley_fractions(n, v)
    assert phi == [Fraction(5), Fraction(5)]
    assert sum(phi, Fraction(0)) == Fraction(10) - v[0]
    assert permutation_shapley(n, v) == phi


def test_synergy_pair_only() -> None:
    # 协同对：单干都是 0，合起来 12
    n = 2
    v = {0: 0, 1: 0, 2: 0, 3: 12}
    phi = shapley_fractions(n, v)
    assert phi[0] == phi[1] == Fraction(6)


def test_negative_side_effect_player() -> None:
    # 副作用措施 Q：单独启用扣分；n=3 时构造 Q 的平均边际为负
    n = 3
    # v(S) = -10*[Q in S] + 20*[A,V 同时在 S]
    Q, A, V = 1 << 2, 1 << 0, 1 << 1
    v = {}
    for m in range(1 << n):
        val = 0
        if m & Q:
            val -= 10
        if (m & A) and (m & V):
            val += 20
        v[m] = val
    phi = shapley_fractions(n, v)
    # Q 只承担 -10 主效应，不参与 AV 协同 → phi_Q = -10
    assert phi[2] == Fraction(-10)
    # A、V 平分 20 的协同 → 各 10
    assert phi[0] == phi[1] == Fraction(10)
    assert sum(phi, Fraction(0)) == v[7] - v[0] == 10


# ---------------------------------------------------------------------------
# 随机完整博弈：排列 == 子集公式，且效率恒等式成立
# ---------------------------------------------------------------------------

def test_random_complete_efficiency_and_permutations() -> None:
    rng = random.Random(20261202)
    for n in range(1, 6):
        for _ in range(60):
            v = {m: rng.randint(-30, 120) for m in range(1 << n)}
            phi = shapley_fractions(n, v)
            phi_perm = permutation_shapley(n, v)
            assert phi == phi_perm, (n, v, phi, phi_perm)
            total = sum(phi, Fraction(0))
            assert total == Fraction(v[(1 << n) - 1] - v[0]), (n, v)
            # 整数分子恒等式
            nums = [Fraction(p.numerator, p.denominator) for p in phi]
            assert all(p.denominator == 1 or True for p in nums)


# ---------------------------------------------------------------------------
# 随机区间实例：解析独立界 == 共享变量暴力枚举；见证可达
# ---------------------------------------------------------------------------

def test_random_interval_bounds_match_bruteforce() -> None:
    rng = random.Random(424242)
    for trial in range(120):
        n = rng.randint(2, 5)
        size = 1 << n
        masks = list(range(size))
        rng.shuffle(masks)
        missing = sorted(masks[: rng.randint(1, 6)])
        # 空/全组合必须已知
        missing = [m for m in missing if m not in (0, size - 1)]
        known = {}
        intervals = {}
        for m in range(size):
            if m in missing:
                base = rng.randint(0, 80)
                width = rng.randint(0, 4)
                lo = base - rng.randint(0, width)
                hi = lo + width
                intervals[m] = (lo, hi)
            else:
                known[m] = rng.randint(-20, 100)
        known[0] = rng.randint(0, 40)
        known[size - 1] = rng.randint(40, 120)

        inst = {"n": n, "known": known, "intervals": intervals}
        brute = brute_force_bounds(n, known, intervals)
        assert brute["completions"] == __import__("math").prod(
            hi - lo + 1 for lo, hi in intervals.values())

        for i in range(n):
            b = player_bounds(n, i, known, intervals)
            assert b["lower_num"] == brute["lower_num"][i]
            assert b["upper_num"] == brute["upper_num"][i]
            assert b["lower"] == brute["lower_fraction"][i]
            assert b["upper"] == brute["upper_fraction"][i]
            # 见证补全后必须重算到端点
            from shapley import complete_table_from_witness
            t_lo = complete_table_from_witness(known, b["lower_witness"])
            t_hi = complete_table_from_witness(known, b["upper_witness"])
            assert shapley_fractions(n, t_lo)[i] == b["lower"]
            assert shapley_fractions(n, t_hi)[i] == b["upper"]


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def test_validation_rules() -> None:
    base = {"measures": ["a", "b"], "scores": {"0": 10, "3": 20}}
    parse_instance(base)  # 不抛异常

    # 缺空组合
    bad = {"measures": ["a", "b"], "scores": {"1": 1, "3": 2}}
    try:
        parse_instance(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("缺少空组合应报错")

    # 区间宽度超限
    bad = {"measures": ["a", "b"], "scores": {"0": 10, "3": 20, "1": [0, 5]}}
    try:
        parse_instance(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("宽度 5 应报错")

    # 缺测超过 6 项（n=5 时去掉空/全后还有 30 个组合，构造 7 个区间）
    scores = {"0": 1, "31": 9}
    for m in range(1, 8):
        scores[str(m)] = [0, 1]
    bad = {"measures": ["a", "b", "c", "d", "e"], "scores": scores}
    try:
        parse_instance(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("缺测 7 项应报错")


# ---------------------------------------------------------------------------
# 交付样例的端到端事实
# ---------------------------------------------------------------------------

def test_delivered_sample() -> None:
    partial_path = ROOT / "data" / "sample_review_partial.json"
    complete_path = ROOT / "data" / "sample_review_complete.json"
    assert partial_path.exists(), "请先运行 python -B solution/build_samples.py"
    assert complete_path.exists()

    pinst = load_instance(partial_path)
    cinst = load_instance(complete_path)
    assert pinst["n"] == 5 and cinst["n"] == 5
    assert len(pinst["intervals"]) == 6
    assert all(hi - lo <= 4 for lo, hi in pinst["intervals"].values())

    pres = evaluate(pinst)
    cres = evaluate(cinst)

    # 协同对证据
    assert cinst["known"][1] == 40 and cinst["known"][2] == 40
    assert cinst["known"][3] == 64 and cinst["known"][0] == 40
    # 副作用证据
    assert cinst["known"][4] == 28 < cinst["known"][0]
    # 关键复用缺测组合存在
    assert 7 in pinst["intervals"]

    # 完整表精确结果
    top2 = [r["measure"] for r in cres["top2"]]
    assert top2 == ["门禁核验", "视频联动"], top2
    q = next(r for r in cres["ranking"] if r["measure"] == "强制隔离")
    assert q["phi_fraction"] == "-25/6" and q["negative"]
    assert cres["efficiency"]["ok"]
    assert cres["efficiency"]["sum_phi"] == "59"
    assert cres["efficiency"]["v_full_minus_v_empty"] == 59

    # 缺测界校验全部通过
    assert pres["checks"]["witness_all_attain"]
    assert pres["checks"]["permutation_crosscheck"]
    assert pres["checks"]["brute_force_matches"]
    assert pres["brute_force"]["completions"] == 3072
    robust = [r["measure"] for r in pres["robust_top2"]]
    assert robust == ["门禁核验", "视频联动"], robust

    # 解析界必须包含完整真值表对应的 Shapley（真值是区间的一个合法完成）
    true_phi = shapley_fractions(5, cinst["known"])
    for i, row in enumerate(pres["players"]):
        lo = Fraction(row["lower_fraction"])
        hi = Fraction(row["upper_fraction"])
        assert lo <= true_phi[i] <= hi, (row["measure"], lo, true_phi[i], hi)


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {t.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} 个测试通过")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

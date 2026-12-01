#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""安全处置贡献的反事实分摊：Shapley 边际分摊 + 缺测区间可达界。

核心约定
--------
* 至多 n=5 项措施，每项措施对应一个二进制位 ``bit i``（权重 ``1<<i``），
  组合用位掩码 ``mask`` 表示；``mask & (1<<i)`` 非零表示第 i 项措施启用。
* 演练分数为整数，越高越好。空组合 ``mask=0`` 与全组合 ``mask=(1<<n)-1``
  必须给出精确整数分。
* 其余组合可以给精确整数分，或给一个整数闭区间 ``[lo, hi]`` 表示缺测。
* Shapley 加权边际贡献（所有 n! 个排列的平均边际改善）：

    phi_i = sum_{S subseteq N\\{i}}
                |S|! (n-|S|-1)! / n! * (v(S|{i}) - v(S))

  为保持精确，代码在 ``n!`` 的整数分子上计算：

    Num_i = sum_S |S|! (n-|S|-1)! * (v(S|{i}) - v(S))
    phi_i = Num_i / n!      （Fraction 约分）

缺测处理
--------
每个缺测组合 ``m`` 是**同一个全局变量** ``x_m in [lo_m, hi_m]``，在所有
排列/所有措施的边际项里复用，绝不按出现次数复制成独立变量。由于 ``Num_i``
对各组合值是线性的，每个缺测变量在 ``Num_i`` 中的系数 ``c_{i,m}`` 是固定
整数：

* ``c>0``：下界取 ``x_m=lo``、上界取 ``x_m=hi``；
* ``c<0``：下界取 ``x_m=hi``、上界取 ``x_m=lo``；
* ``c=0``：任意取值不影响。

由此得到每个措施 ``phi_i`` 的**独立可达**上下界，以及各自端点的一套
组合值见证（witness）。不同措施的端点见证不需要是同一张完成表。

用法
----
    python -B shapley.py instance.json [--json out.json] [--md out.md] [--no-brute]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
from typing import Any

MAX_MEASURES = 5
MAX_MISSING = 6
MAX_INTERVAL_WIDTH = 4  # hi - lo <= 4（整数宽度）

FACT = [math.factorial(k) for k in range(MAX_MEASURES + 2)]


# ---------------------------------------------------------------------------
# 输入解析与校验
# ---------------------------------------------------------------------------

def parse_mask_key(key: str, n: int) -> int:
    """把 JSON 对象键解析为位掩码。

    规范形式是十进制掩码字符串（如 ``"3"`` 表示 bit0+bit1）；
    也接受长度恰为 n 的定长二进制串（如 n=5 时 ``"00011"`` == 掩码 3，
    即标准 MSB 优先写法）。
    """
    s = str(key).strip()
    if not s:
        raise ValueError("空的组合键")
    if len(s) == n and all(ch in "01" for ch in s):
        return int(s, 2)
    try:
        return int(s, 0)
    except ValueError as exc:
        raise ValueError(f"无法识别的组合键 {key!r}") from exc


def parse_instance(obj: dict[str, Any]) -> dict[str, Any]:
    """解析并校验实例，返回标准化结构。

    返回::

        {
          "title": str, "measures": [str, ...], "n": int,
          "known": {mask: int},
          "intervals": {mask: (lo, hi)},
          "key_convention": str,
        }
    """
    measures = obj.get("measures")
    if not isinstance(measures, list) or not (1 <= len(measures) <= MAX_MEASURES):
        raise ValueError(f"measures 必须是 1..{MAX_MEASURES} 项措施的列表")
    if len(set(measures)) != len(measures):
        raise ValueError("措施名称不能重复")
    n = len(measures)
    size = 1 << n

    raw_scores = obj.get("scores")
    if not isinstance(raw_scores, dict) or not raw_scores:
        raise ValueError("scores 必须是非空对象：{组合键: 整数分 或 [lo, hi]}")

    known: dict[int, int] = {}
    intervals: dict[int, tuple[int, int]] = {}

    for key, val in raw_scores.items():
        if str(key).startswith("_"):
            continue  # 允许 _comment 之类的说明键
        mask = parse_mask_key(key, n)
        if not (0 <= mask < size):
            raise ValueError(f"组合键 {key!r} 解析出掩码 {mask} 超出 n={n} 范围")

        if isinstance(val, bool):
            raise ValueError(f"组合 {key}: 分数不能是布尔值")
        if isinstance(val, int):
            known[mask] = val
        elif isinstance(val, float) and val.is_integer():
            known[mask] = int(val)
        elif isinstance(val, (list, tuple)) and len(val) == 2:
            lo, hi = val
            _validate_interval(mask, lo, hi)
            intervals[mask] = (int(lo), int(hi))
        elif isinstance(val, dict) and "lo" in val and "hi" in val:
            lo, hi = val["lo"], val["hi"]
            _validate_interval(mask, lo, hi)
            intervals[mask] = (int(lo), int(hi))
        else:
            raise ValueError(
                f"组合 {key}: 值必须是整数分或 [lo, hi] 闭区间，收到 {val!r}"
            )

    empty, full = 0, size - 1
    if empty not in known:
        raise ValueError("空组合（掩码 0，键 \"0\" 或全 0 二进制串）必须给精确整数分")
    if full not in known:
        raise ValueError(f"全组合（掩码 {full}）必须给精确整数分")
    if len(intervals) > MAX_MISSING:
        raise ValueError(f"缺测组合最多 {MAX_MISSING} 项，实际 {len(intervals)} 项")

    return {
        "title": str(obj.get("title", "未命名实例")),
        "measures": [str(m) for m in measures],
        "n": n,
        "known": known,
        "intervals": intervals,
        "key_convention": obj.get("key_convention", ""),
    }


def _validate_interval(mask: int, lo: Any, hi: Any) -> None:
    if isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError(f"掩码 {mask}: 区间端点不能是布尔值")
    if not isinstance(lo, int) or not isinstance(hi, int):
        if isinstance(lo, float) and isinstance(hi, float) and lo.is_integer() and hi.is_integer():
            lo, hi = int(lo), int(hi)
        else:
            raise ValueError(f"掩码 {mask}: 区间端点必须是整数，收到 [{lo!r}, {hi!r}]")
    if lo > hi:
        raise ValueError(f"掩码 {mask}: 区间下界 {lo} 大于上界 {hi}")
    if hi - lo > MAX_INTERVAL_WIDTH:
        raise ValueError(
            f"掩码 {mask}: 区间整数宽度 {hi - lo} 超过 {MAX_INTERVAL_WIDTH}"
        )


def load_instance(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return parse_instance(json.load(f))


# ---------------------------------------------------------------------------
# 掩码 / 名称工具
# ---------------------------------------------------------------------------

def members_of(mask: int, measures: list[str]) -> list[str]:
    return [measures[i] for i in range(len(measures)) if (mask >> i) & 1]


def coalition_label(mask: int, measures: list[str]) -> str:
    names = members_of(mask, measures)
    return "∅（空组合）" if not names else "{" + "、".join(names) + "}"


def mask_key(mask: int, n: int) -> str:
    """规范的十进制掩码键。"""
    return str(mask)


# ---------------------------------------------------------------------------
# 精确 Shapley 计算
# ---------------------------------------------------------------------------

def shapley_numerators(n: int, values: dict[int, int]) -> list[int]:
    """返回每个措施 phi_i 在分母 n! 下的整数分子 Num_i。

    ``values`` 必须覆盖全部 ``2^n`` 个组合的精确整数分。
    """
    size = 1 << n
    num = [0] * n
    for i in range(n):
        bit = 1 << i
        for s in range(size):
            if s & bit:
                continue
            k = s.bit_count()
            weight_factor = FACT[k] * FACT[n - 1 - k]
            marginal = values[s | bit] - values[s]
            num[i] += weight_factor * marginal
    return num


def shapley_fractions(n: int, values: dict[int, int]) -> list[Fraction]:
    num = shapley_numerators(n, values)
    denom = FACT[n]
    return [Fraction(num[i], denom) for i in range(n)]


def permutation_shapley(n: int, values: dict[int, int]) -> list[Fraction]:
    """直接枚举全部 n! 个排列求平均边际（交叉校验用）。"""
    sums = [0] * n
    for order in permutations(range(n)):
        prev = 0
        for i in order:
            cur = prev | (1 << i)
            sums[i] += values[cur] - values[prev]
            prev = cur
    denom = FACT[n]
    return [Fraction(sums[i], denom) for i in range(n)]


def player_coefficients(n: int, i: int) -> list[int]:
    """Num_i 关于每个组合值 v[mask] 的整数系数 c_{i,mask}。"""
    size = 1 << n
    coef = [0] * size
    bit = 1 << i
    for s in range(size):
        if s & bit:
            continue
        k = s.bit_count()
        a = FACT[k] * FACT[n - 1 - k]  # 该项的 n! 分子权重因子
        coef[s | bit] += a             # v(S∪{i}) 为正
        coef[s] -= a                   # v(S) 为负
    return coef


# ---------------------------------------------------------------------------
# 缺测区间：独立可达上下界 + 见证
# ---------------------------------------------------------------------------

def player_bounds(
    n: int,
    i: int,
    known: dict[int, int],
    intervals: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    """求措施 i 的 phi_i 在共享变量约束下的独立可达 [下界, 上界]。"""
    coef = player_coefficients(n, i)
    base_num = sum(coef[m] * v for m, v in known.items())

    low_num = base_num
    high_num = base_num
    lower_witness: dict[int, int] = {}
    upper_witness: dict[int, int] = {}

    for m in sorted(intervals):
        lo, hi = intervals[m]
        c = coef[m]
        if c > 0:
            low_num += c * lo
            high_num += c * hi
            lower_witness[m] = lo
            upper_witness[m] = hi
        elif c < 0:
            # 系数为负：变量越大，目标越小
            low_num += c * hi
            high_num += c * lo
            lower_witness[m] = hi
            upper_witness[m] = lo
        else:
            lower_witness[m] = lo
            upper_witness[m] = lo

    denom = FACT[n]
    return {
        "player_index": i,
        "coef": coef,
        "base_num": base_num,
        "lower_num": low_num,
        "upper_num": high_num,
        "lower": Fraction(low_num, denom),
        "upper": Fraction(high_num, denom),
        "lower_witness": lower_witness,
        "upper_witness": upper_witness,
    }


def all_bounds(instance: dict[str, Any]) -> list[dict[str, Any]]:
    n = instance["n"]
    return [
        player_bounds(n, i, instance["known"], instance["intervals"])
        for i in range(n)
    ]


def complete_table_from_witness(
    known: dict[int, int], witness: dict[int, int]
) -> dict[int, int]:
    table = dict(known)
    table.update(witness)
    return table


# ---------------------------------------------------------------------------
# 暴力枚举全部整数完成表（独立校验解析界）
# ---------------------------------------------------------------------------

def brute_force_bounds(
    n: int,
    known: dict[int, int],
    intervals: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    """枚举每个区间内的全部整数取值组合，逐张完成表算 Shapley 分子。

    缺测 ≤6、每个区间整数点 ≤5（宽度 ≤4）时最多 5^6=15625 张表。
    关键：同一张完成表里同一缺测组合只有一个取值（共享变量），
    因此这里枚举的正是“复用同一变量”的全部联合赋值。
    """
    masks = sorted(intervals)
    value_ranges = [range(lo, hi + 1) for _, (lo, hi) in
                    ((m, intervals[m]) for m in masks)]
    total_completions = 1
    for r in value_ranges:
        total_completions *= len(r)

    best_low_num = [None] * n
    best_high_num = [None] * n
    low_wit: list[dict[int, int] | None] = [None] * n
    high_wit: list[dict[int, int] | None] = [None] * n
    seen = 0

    for combo in product(*value_ranges):
        values = dict(known)
        witness = dict(zip(masks, combo))
        values.update(witness)
        nums = shapley_numerators(n, values)
        seen += 1
        for i, num in enumerate(nums):
            if best_low_num[i] is None or num < best_low_num[i]:
                best_low_num[i] = num
                low_wit[i] = dict(witness)
            if best_high_num[i] is None or num > best_high_num[i]:
                best_high_num[i] = num
                high_wit[i] = dict(witness)

    denom = FACT[n]
    return {
        "completions": seen,
        "total_expected": total_completions,
        "lower_num": best_low_num,
        "upper_num": best_high_num,
        "lower_fraction": [Fraction(best_low_num[i], denom) for i in range(n)],  # type: ignore[arg-type]
        "upper_fraction": [Fraction(best_high_num[i], denom) for i in range(n)],  # type: ignore[arg-type]
        "lower_witness": low_wit,
        "upper_witness": high_wit,
    }


# ---------------------------------------------------------------------------
# 顶层评估
# ---------------------------------------------------------------------------

def fraction_str(x: Fraction) -> str:
    """精确分数的展示形式：整数或 'a/b'（已约分）。"""
    if x.denominator == 1:
        return str(x.numerator)
    return f"{x.numerator}/{x.denominator}"


def evaluate(instance: dict[str, Any], do_brute: bool = True) -> dict[str, Any]:
    """对实例执行全部计算与校验，返回可 JSON 序列化的结果字典。"""
    n = instance["n"]
    measures = instance["measures"]
    known = instance["known"]
    intervals = instance["intervals"]
    denom = FACT[n]
    complete = not intervals

    result: dict[str, Any] = {
        "title": instance["title"],
        "n": n,
        "measures": measures,
        "complete": complete,
        "known_count": len(known),
        "missing_count": len(intervals),
        "denominator": denom,
        "checks": {},
        "players": [],
    }

    # 排列枚举 vs 子集公式：在每张已知/见证表上都可交叉验证。
    # 对完全已知实例直接计算精确 Shapley。
    if complete:
        phi = shapley_fractions(n, known)
        phi_perm = permutation_shapley(n, known)
        result["checks"]["permutation_equals_subset"] = all(
            phi[i] == phi_perm[i] for i in range(n)
        )
        target = known[(1 << n) - 1] - known[0]
        total = sum(phi, Fraction(0))
        result["efficiency"] = {
            "sum_phi": fraction_str(total),
            "v_full_minus_v_empty": target,
            "ok": total == Fraction(target),
        }
        ranking = sorted(range(n), key=lambda i: phi[i], reverse=True)
        result["ranking"] = [
            {
                "rank": r + 1,
                "measure": measures[i],
                "phi_fraction": fraction_str(phi[i]),
                "phi_decimal": round(float(phi[i]), 6),
                "negative": phi[i] < 0,
            }
            for r, i in enumerate(ranking)
        ]
        result["top2"] = [
            {"measure": measures[i], "phi_fraction": fraction_str(phi[i]),
             "phi_decimal": round(float(phi[i]), 6)}
            for i in ranking[:2]
        ]
        for i in range(n):
            result["players"].append({
                "index": i,
                "measure": measures[i],
                "phi_fraction": fraction_str(phi[i]),
                "phi_decimal": round(float(phi[i]), 6),
                "phi_exact": {"numerator": phi[i].numerator,
                              "denominator": phi[i].denominator},
            })
        return result

    # ---- 缺测情形：逐措施独立可达界 + 见证校验 ----
    bounds = all_bounds(instance)

    # 解析界 vs 暴力枚举全部联合完成表
    brute = brute_force_bounds(n, known, intervals) if do_brute else None
    brute_ok = True
    if brute is not None:
        for i in range(n):
            if (brute["lower_num"][i] != bounds[i]["lower_num"]
                    or brute["upper_num"][i] != bounds[i]["upper_num"]):
                brute_ok = False
        result["brute_force"] = {
            "completions": brute["completions"],
            "matches_analytic_bounds": brute_ok,
        }

    witness_checks = []
    for b in bounds:
        i = b["player_index"]
        row: dict[str, Any] = {
            "index": i,
            "measure": measures[i],
            "lower_fraction": fraction_str(b["lower"]),
            "upper_fraction": fraction_str(b["upper"]),
            "lower_decimal": round(float(b["lower"]), 6),
            "upper_decimal": round(float(b["upper"]), 6),
            "width_fraction": fraction_str(b["upper"] - b["lower"]),
            "midpoint_fraction": fraction_str((b["lower"] + b["upper"]) / 2),
            "lower_witness": _witness_json(instance, b["lower_witness"], b["lower"]),
            "upper_witness": _witness_json(instance, b["upper_witness"], b["upper"]),
        }
        # 用见证补全后重算，确认达到端点
        for endpoint, key in (("lower", "lower_witness"), ("upper", "upper_witness")):
            table = complete_table_from_witness(known, b[key])
            phi_w = shapley_fractions(n, table)[i]
            target_f = b[endpoint]
            ok = phi_w == target_f
            witness_checks.append({
                "measure": measures[i], "endpoint": endpoint,
                "witness_recomputed": fraction_str(phi_w),
                "bound": fraction_str(target_f), "attains": ok,
            })
            # 同时交叉验证排列枚举
            phi_perm = permutation_shapley(n, table)[i]
            if phi_perm != phi_w:
                ok = False
                witness_checks[-1]["permutation_crosscheck"] = False
            else:
                witness_checks[-1]["permutation_crosscheck"] = True
        row["witness_attainment_ok"] = all(
            c["attains"] for c in witness_checks if c["measure"] == measures[i]
        )
        result["players"].append(row)

    result["checks"]["witness_all_attain"] = all(c["attains"] for c in witness_checks)
    result["checks"]["permutation_crosscheck"] = all(
        c.get("permutation_crosscheck", True) for c in witness_checks
    )
    result["checks"]["brute_force_matches"] = brute_ok
    result["witness_checks"] = witness_checks

    # 区间形式下的稳健排序参考：按区间中点排序（仅作参考，不是点估计）
    mid_rank = sorted(
        range(n),
        key=lambda i: (bounds[i]["lower"] + bounds[i]["upper"]) / 2,
        reverse=True,
    )
    result["midpoint_ranking_reference"] = [
        {"rank": r + 1, "measure": measures[i],
         "midpoint_fraction": fraction_str((bounds[i]["lower"] + bounds[i]["upper"]) / 2)}
        for r, i in enumerate(mid_rank)
    ]
    # 稳健前二：前两名各自的下界都不低于其余任何人的上界
    result["robust_top2"] = _robust_top2(measures, bounds)

    # 引用统计：每个缺测组合在 n! 排列的边际槽位中被引用的次数
    result["reference_counts"] = _reference_counts(n, intervals)
    return result


def _witness_json(
    instance: dict[str, Any], witness: dict[int, int], bound_f: Fraction
) -> dict[str, Any]:
    n = instance["n"]
    measures = instance["measures"]
    combos = []
    for m in sorted(witness):
        combos.append({
            "mask": m,
            "mask_binary": format(m, f"0{n}b"),
            "members": members_of(m, measures),
            "value": witness[m],
            "interval": list(instance["intervals"][m]),
        })
    return {
        "bound_fraction": fraction_str(bound_f),
        "missing_values": combos,
        "full_table": _full_table_json(instance, witness),
    }


def _full_table_json(
    instance: dict[str, Any], witness: dict[int, int]
) -> list[dict[str, Any]]:
    n = instance["n"]
    measures = instance["measures"]
    table = dict(instance["known"])
    table.update(witness)
    out = []
    for m in range(1 << n):
        out.append({
            "mask": m,
            "mask_binary": format(m, f"0{n}b"),
            "coalition": coalition_label(m, measures),
            "value": table[m],
            "missing": m in instance["intervals"],
        })
    return out


def _robust_top2(
    measures: list[str], bounds: list[dict[str, Any]]
) -> list[dict[str, Any]] | None:
    """若存在两个措施，其各自下界 >= 所有其他措施的上界，则给出稳健前二。"""
    order = sorted(range(len(measures)), key=lambda i: bounds[i]["lower"], reverse=True)
    top2 = order[:2]
    for i in top2:
        for j in range(len(measures)):
            if j in top2:
                continue
            if bounds[i]["lower"] < bounds[j]["upper"]:
                return None
    return [
        {"measure": measures[i],
        "lower_fraction": fraction_str(bounds[i]["lower"]),
        "upper_fraction": fraction_str(bounds[i]["upper"])}
        for i in top2
    ]


def _reference_counts(n: int, intervals: dict[int, tuple[int, int]]) -> list[dict[str, Any]]:
    """统计每个缺测组合在全部 n! 排列 × n 个边际项中的变量引用次数。

    组合 T（大小 t）在边际槽位中既可作为“进入前前缀 S”，也可作为
    “进入后 coalition S∪{i}”。边界组合 ∅/N 各只扮演一个角色；
    内部组合每侧出现 t!(n-t)! 次，合计 2 t!(n-t)! 次。
    这些引用共享同一个变量（本模块的线性系数已把它们聚合）。
    """
    out = []
    for m in sorted(intervals):
        t = m.bit_count()
        if t == 0 or t == n:
            count = FACT[t] * FACT[n - t]
            roles = "仅作为进入前前缀" if t == 0 else "仅作为进入后全组合"
        else:
            count = 2 * FACT[t] * FACT[n - t]
            roles = "进入前前缀 + 进入后组合"
        out.append({
            "mask": m,
            "size": t,
            "permutation_slot_references": count,
            "roles": roles,
        })
    return out


# ---------------------------------------------------------------------------
# JSON 输出 / CLI
# ---------------------------------------------------------------------------

def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return fraction_str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def print_console_summary(result: dict[str, Any]) -> None:
    out = sys.stdout
    print(f"== {result['title']} ==")
    print(f"措施数 n={result['n']}；已知 {result['known_count']} 项，"
          f"缺测 {result['missing_count']} 项；分母 n!={result['denominator']}")
    if result["complete"]:
        print("\n精确 Shapley 加权边际贡献（所有排列平均）：")
        for row in result["ranking"]:
            flag = "  [负贡献]" if row["negative"] else ""
            print(f"  #{row['rank']} {row['measure']:<6} "
                  f"phi = {row['phi_fraction']:<10} ≈ {row['phi_decimal']:.4f}{flag}")
        eff = result["efficiency"]
        print(f"\n效率校验：Σφ = {eff['sum_phi']}，"
              f"v(N)-v(∅) = {eff['v_full_minus_v_empty']}，"
              f"一致 = {eff['ok']}")
        print(f"排列枚举==子集公式：{result['checks']['permutation_equals_subset']}")
        print(f"贡献最大前两项：{[t['measure'] + '(' + t['phi_fraction'] + ')' for t in result['top2']]}")
        return

    print("\n各措施加权边际贡献的独立可达界（精确分数）：")
    for row in result["players"]:
        print(f"  {row['measure']:<6} phi ∈ [{row['lower_fraction']}, "
              f"{row['upper_fraction']}]  "
              f"(≈[{row['lower_decimal']:.3f}, {row['upper_decimal']:.3f}], "
              f"宽 {row['width_fraction']})  "
              f"见证达标={row['witness_attainment_ok']}")
    bc = result.get("brute_force")
    if bc:
        print(f"\n暴力枚举 {bc['completions']} 张联合完成表，"
              f"与解析界一致：{bc['matches_analytic_bounds']}")
    print(f"全部端点见证重算达标：{result['checks']['witness_all_attain']}")
    print(f"排列交叉校验：{result['checks']['permutation_crosscheck']}")
    if result.get("robust_top2"):
        print("稳健前二（下界均压过其余上界）："
              + ", ".join(f"{r['measure']}∈[{r['lower_fraction']},{r['upper_fraction']}]"
                          for r in result["robust_top2"]))
    else:
        print("不存在区间意义下的稳健前二（界有交叠）；参考中点排序："
              + ", ".join(f"{r['measure']}({r['midpoint_fraction']})"
                          for r in result["midpoint_ranking_reference"]))
    print("\n缺测组合的排列引用次数（同一变量复用）：")
    for r in result["reference_counts"]:
        print(f"  mask={r['mask']:>2} (大小{r['size']}) 引用 {r['permutation_slot_references']} 次 —— {r['roles']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="安全处置贡献的反事实分摊（Shapley + 区间可达界）")
    ap.add_argument("instance", help="实例 JSON 路径")
    ap.add_argument("--json", dest="json_out", help="把完整结果写入 JSON 文件")
    ap.add_argument("--md", dest="md_out", help="把 Markdown 报告写入文件（需配合 report 生成器）")
    ap.add_argument("--no-brute", action="store_true", help="跳过暴力枚举校验")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    inst = load_instance(args.instance)
    result = evaluate(inst, do_brute=not args.no_brute)
    print_console_summary(result)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(to_jsonable(result), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n完整结果已写入 {args.json_out}")
    if args.md_out:
        from report import render_markdown  # 同目录报告生成器
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(inst, result), encoding="utf-8")
        print(f"Markdown 报告已写入 {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

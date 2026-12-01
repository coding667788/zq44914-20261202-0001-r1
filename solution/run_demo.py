#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键演示：加载两个样例实例 → 计算/校验 → 写出 JSON、Markdown 报告、排列明细 CSV。

从工作区根目录运行：
    python -B solution/run_demo.py
"""

from __future__ import annotations

import csv
import json
import sys
from fractions import Fraction
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import build_samples  # noqa: E402
import report as report_mod  # noqa: E402
from shapley import (  # noqa: E402
    evaluate,
    fraction_str,
    load_instance,
    shapley_fractions,
    to_jsonable,
)


def write_permutation_csv(inst: dict, path: Path) -> None:
    """导出完整表上全部 n! 个排列中每个措施的一次边际改善。"""
    n = inst["n"]
    measures = inst["measures"]
    values = inst["known"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["排列序号", "措施顺序（先→后）"] + [f"边际_{m}" for m in measures])
        sums = [0] * n
        idx = 0
        for order in permutations(range(n)):
            idx += 1
            prev = 0
            marginals: dict[int, int] = {}
            seq_names = []
            for i in order:
                cur = prev | (1 << i)
                mg = values[cur] - values[prev]
                marginals[i] = mg
                sums[i] += mg
                seq_names.append(measures[i])
                prev = cur
            writer.writerow([idx, " > ".join(seq_names)] + [marginals[i] for i in range(n)])
        denom = 1
        for k in range(2, n + 1):
            denom *= k
        writer.writerow(
            ["平均（Shapley）", "全部 5! 排列等权平均"]
            + [f"{fraction_str(Fraction(sums[i], denom))} ({sums[i]}/{denom})"
               for i in range(n)]
        )
        writer.writerow(["边际合计/排列", "每行边际之和恒等于 v(N)-v(∅)=59"]
                        + ["" for _ in range(n)])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    data_dir = ROOT / "data"
    out_dir = ROOT / "out"
    out_dir.mkdir(exist_ok=True)

    # 确保样例数据存在（幂等重建）
    build_samples.main()

    partial_inst = load_instance(data_dir / "sample_review_partial.json")
    complete_inst = load_instance(data_dir / "sample_review_complete.json")

    print("\n" + "=" * 70)
    print("评估缺测区间实例")
    print("=" * 70)
    partial_res = evaluate(partial_inst, do_brute=True)
    print_partial = True
    from shapley import print_console_summary
    print_console_summary(partial_res)

    print("\n" + "=" * 70)
    print("评估完整复测表实例")
    print("=" * 70)
    complete_res = evaluate(complete_inst, do_brute=False)
    print_console_summary(complete_res)

    # ---- 硬性断言（任一失败则退出码 1）----
    assert partial_res["checks"]["witness_all_attain"] is True
    assert partial_res["checks"]["permutation_crosscheck"] is True
    assert partial_res["checks"]["brute_force_matches"] is True
    assert complete_res["checks"]["permutation_equals_subset"] is True
    assert complete_res["efficiency"]["ok"] is True
    assert complete_res["top2"][0]["measure"] == "门禁核验"
    assert complete_res["top2"][1]["measure"] == "视频联动"
    q = next(r for r in complete_res["ranking"] if r["measure"] == "强制隔离")
    assert q["phi_fraction"] == "-25/6" and q["negative"] is True
    assert partial_res["robust_top2"] and [r["measure"] for r in partial_res["robust_top2"]] == [
        "门禁核验", "视频联动"]
    assert partial_res["brute_force"]["completions"] == 3072

    # ---- 写产物 ----
    (out_dir / "results_partial.json").write_text(
        json.dumps(to_jsonable(partial_res), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "results_complete.json").write_text(
        json.dumps(to_jsonable(complete_res), ensure_ascii=False, indent=2), encoding="utf-8")

    report_md = report_mod.render_combined(partial_inst, partial_res,
                                            complete_inst, complete_res)
    (out_dir / "复盘分摊报告.md").write_text(report_md, encoding="utf-8")
    (HERE / "REPORT.md").write_text(report_md, encoding="utf-8")

    write_permutation_csv(complete_inst, out_dir / "permutation_marginals_complete.csv")

    # 界汇总 CSV
    with (out_dir / "bounds_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["措施", "下界分数", "上界分数", "下界小数", "上界小数", "区间宽度"])
        for row in partial_res["players"]:
            w.writerow([row["measure"], row["lower_fraction"], row["upper_fraction"],
                        row["lower_decimal"], row["upper_decimal"], row["width_fraction"]])

    print("\n" + "=" * 70)
    print("全部校验通过，产物已写出：")
    for p in ["out/results_partial.json", "out/results_complete.json",
              "out/复盘分摊报告.md", "solution/REPORT.md",
              "out/permutation_marginals_complete.csv", "out/bounds_summary.csv"]:
        print("  -", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

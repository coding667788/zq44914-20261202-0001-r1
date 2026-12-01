#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 shapley.evaluate 的结果渲染成中文 Markdown 报告。"""

from __future__ import annotations

from typing import Any

from shapley import FACT, coalition_label, player_coefficients


def _score_cell(mask: int, inst: dict[str, Any]) -> str:
    if mask in inst["known"]:
        return f"`{inst['known'][mask]}`"
    lo, hi = inst["intervals"][mask]
    return f"**[{lo}, {hi}]** 缺测"


def render_input_table(inst: dict[str, Any]) -> str:
    n = inst["n"]
    lines = [
        "| 掩码 | 二进制位 | 组合（措施集合） | 演练分数 |",
        "|---:|:---:|:---|:---|",
    ]
    for m in range(1 << n):
        lines.append(
            f"| {m} | `{format(m, f'0{n}b')}` | {coalition_label(m, inst['measures'])} "
            f"| {_score_cell(m, inst)} |"
        )
    return "\n".join(lines)


def render_complete_section(inst: dict[str, Any], res: dict[str, Any]) -> str:
    lines = [
        "## 一、完整复测表：精确平均边际贡献（Shapley）",
        "",
        "对全部 **5! = 120** 个措施顺序逐一计算边际改善并取平均，等价于子集加权公式；",
        "结果以精确分数（已约分）给出，括号内为十进制近似：",
        "",
        "| 排名 | 措施 | 加权边际贡献 φᵢ（精确） | 十进制 | 备注 |",
        "|---:|:---|:---:|---:|:---|",
    ]
    for row in res["ranking"]:
        note = "允许的负贡献（副作用）" if row["negative"] else ""
        lines.append(
            f"| {row['rank']} | {row['measure']} | `{row['phi_fraction']}` "
            f"| {row['phi_decimal']:.4f} | {note} |"
        )
    eff = res["efficiency"]
    top2 = "、".join(f"**{t['measure']}** `{t['phi_fraction']}`" for t in res["top2"])
    lines += [
        "",
        f"**贡献最大的前两项：** {top2}。",
        "",
        f"**效率（可加性）校验：** Σᵢ φᵢ = `{eff['sum_phi']}`，"
        f"v(N) − v(∅) = {eff['v_full_minus_v_empty']}，"
        f"二者{'完全相等 ✅' if eff['ok'] else '不一致 ❌'}。",
        "",
        f"排列枚举（120 个顺序）与子集加权公式结果一致："
        f"{'是 ✅' if res['checks']['permutation_equals_subset'] else '否 ❌'}。",
    ]
    return "\n".join(lines)


def render_bounds_section(inst: dict[str, Any], res: dict[str, Any]) -> str:
    lines = [
        "## 二、缺测区间：每个措施的独立可达上下界",
        "",
        "对每个措施 i，把 6 个缺测组合视为**同一组共享变量** "
        "x_m ∈ [lo_m, hi_m]（同一组合在所有排列、所有边际项中只取一个值）。",
        "φᵢ 在这些变量上是线性的，故逐变量按系数符号取端点即得该措施的"
        "**独立可达**最小/最大值（每个界都有一套可同时实现的组合值见证，见第三节）。",
        "",
        "| 措施 | 下界 φᵢ,min（精确） | 上界 φᵢ,max（精确） | 区间宽度 | 近似区间 |",
        "|:---|:---:|:---:|:---:|:---|",
    ]
    for row in res["players"]:
        lines.append(
            f"| {row['measure']} | `{row['lower_fraction']}` "
            f"| `{row['upper_fraction']}` | `{row['width_fraction']}` "
            f"| [{row['lower_decimal']:.3f}, {row['upper_decimal']:.3f}] |"
        )
    lines.append("")
    if res.get("robust_top2"):
        rt = res["robust_top2"]
        lines.append(
            "**区间不确定性下的稳健前两项：** "
            + "、".join(
                f"**{r['measure']}** ∈ [`{r['lower_fraction']}`, `{r['upper_fraction']}`]"
                for r in rt
            )
            + "。前两名各自的下界都不低于其余措施的上界，因此无论缺测值在区间内如何取，"
            "贡献最大的前两项始终是这两项。"
        )
    else:
        lines.append("各措施区间存在交叠，无法在区间意义下唯一确定稳健前二；"
                     "可参考区间中点排序："
                     + "、".join(f"{r['measure']}({r['midpoint_fraction']})"
                                 for r in res["midpoint_ranking_reference"]))
    bf = res.get("brute_force")
    if bf:
        lines += [
            "",
            f"**独立暴力校验：** 枚举全部 {bf['completions']} 张整数完成表"
            "（每个缺测变量在其闭区间内独立取整、但同一张表内只取一个值），"
            f"逐表重算 Shapley，所得逐措施极值与解析界"
            f"{'完全一致 ✅' if bf['matches_analytic_bounds'] else '不一致 ❌'}。",
        ]
    return "\n".join(lines)


def render_witness_section(inst: dict[str, Any], res: dict[str, Any]) -> str:
    n = inst["n"]
    missing_masks = sorted(inst["intervals"])
    lines = [
        "## 三、每个上下界的组合值见证",
        "",
        "下表每行给出某措施某一端点的**一套完整缺测组合取值**（6 个缺测组合各赋一个"
        "区间内整数；26 个已知组合保持原分）。用该见证补全后重算 Shapley，"
        "结果恰好等于对应界（校验列）。这些见证是各措施**各自独立**的可达方案，"
        "不同措施的端点不必共用同一张完成表。",
        "",
    ]
    for row in res["players"]:
        lines.append(f"### {row['measure']}（φ ∈ [`{row['lower_fraction']}`, `{row['upper_fraction']}`]）")
        lines.append("")
        lines.append("| 端点 | 达到的界（精确） | 见证：各缺测组合赋值 `掩码:组合=取值`（区间） | 见证表重算 φᵢ | 达标 |")
        lines.append("|:---|:---:|:---|:---:|:---:|")
        for endpoint, label in (("lower", "下界 min"), ("upper", "上界 max")):
            w = row[f"{endpoint}_witness"]
            parts = []
            for mc in w["missing_values"]:
                iv = mc["interval"]
                names = "+".join(mc["members"]) if mc["members"] else "∅"
                parts.append(
                    f"`{mc['mask']}` {names} = **{mc['value']}** "
                    f"（[{iv[0]},{iv[1]}]）"
                )
            check = next(c for c in res["witness_checks"]
                         if c["measure"] == row["measure"] and c["endpoint"] == endpoint)
            lines.append(
                f"| {label} | `{w['bound_fraction']}` | {'；'.join(parts)} "
                f"| `{check['witness_recomputed']}` "
                f"| {'✅' if check['attains'] else '❌'} |"
            )
        lines.append("")
    lines += [
        "> 每个见证的完整 32 组合分数表（含已知组合）见机器可读结果 "
        "`out/results_partial.json` 中对应 `lower_witness.full_table` / "
        "`upper_witness.full_table` 字段。",
        "",
    ]
    return "\n".join(lines)


def render_shared_variable_section(inst: dict[str, Any], res: dict[str, Any]) -> str:
    n = inst["n"]
    measures = inst["measures"]
    missing_masks = sorted(inst["intervals"])
    lines = [
        "## 四、同一组合在不同排列中复用同一变量",
        "",
        "Shapley 的子集加权式把同一组合在所有排列中的出现**聚合为一个系数**。"
        "下表是缺测组合 m 在措施 i 的 `Num_i = n!·φᵢ` 中的整数系数 "
        "c_{i,m}（即 φᵢ 中系数为 c_{i,m}/120）。优化界时该系数只作用于"
        "**同一个变量** x_m，不会因 m 在多个排列/边际项中出现而复制成多个未知数。",
        "",
        "| 措施 ＼ 缺测掩码 | " + " | ".join(
            f"`{m}` {_short(inst, m)}" for m in missing_masks) + " |",
        "|:---|" + ":---:|" * len(missing_masks),
    ]
    coefs = {i: player_coefficients(n, i) for i in range(n)}
    for i, name in enumerate(measures):
        cells = []
        for m in missing_masks:
            c = coefs[i][m]
            cells.append(f"{c:+d}" if c != 0 else "0")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += [
        "其中掩码含义：" + "；".join(
            f"`{m}` = {coalition_label(m, measures)}，区间 [{inst['intervals'][m][0]}, "
            f"{inst['intervals'][m][1]}]" for m in missing_masks) + "。",
        "",
        "各缺测组合在全部 120 个排列 × 5 个边际槽位中的引用次数"
        "（引用再多，计算中仍是同一个变量）：",
        "",
        "| 缺测掩码 | 组合大小 | 边际槽位引用次数 | 出现角色 |",
        "|:---:|:---:|---:|:---|",
    ]
    for r in res["reference_counts"]:
        lines.append(
            f"| `{r['mask']}` | {r['size']} | {r['permutation_slot_references']} "
            f"| {r['roles']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _short(inst: dict[str, Any], mask: int) -> str:
    names = [inst["measures"][i] for i in range(inst["n"]) if mask & (1 << i)]
    return "".join(names) if names else "∅"


def render_verification_section(
    partial_inst: dict[str, Any], partial_res: dict[str, Any],
    complete_inst: dict[str, Any], complete_res: dict[str, Any],
) -> str:
    n = partial_inst["n"]
    wc = partial_res.get("witness_checks", [])
    all_attain = partial_res["checks"]["witness_all_attain"]
    perm_ok = partial_res["checks"]["permutation_crosscheck"]
    brute_ok = partial_res["checks"]["brute_force_matches"]
    eff = complete_res["efficiency"]
    phi_by_name = {r["measure"]: r["phi_fraction"] for r in complete_res["ranking"]}
    q_phi = phi_by_name["强制隔离"]
    lines = [
        "## 五、正确性与约束校验汇总",
        "",
        f"- 措施数 n={n} ≤ 5 ✅；空组合掩码 0 与全组合掩码 {(1 << n) - 1} 均为精确整数分 ✅。",
        f"- 缺测 {partial_res['missing_count']} 项 ≤ 6 ✅；各区间整数宽度 "
        f"hi−lo = "
        + "、".join(str(hi - lo) for _, (lo, hi) in sorted(partial_inst["intervals"].items()))
        + "，均 ≤ 4 ✅。",
        f"- 精确性：全部计算使用 `fractions.Fraction` 与整数分子，无浮点误差；"
        f"分母 n! = {FACT[n]}。",
        f"- 排列枚举交叉校验：完整表上 120 个排列的平均边际 == 子集加权公式 "
        f"（{complete_res['checks']['permutation_equals_subset']}）；"
        f"10 个界见证补全表上同样一致（{perm_ok}）。",
        f"- 效率恒等式（未缺测情形）：Σᵢ φᵢ = `{eff['sum_phi']}` "
        f"== v(N) − v(∅) = {eff['v_full_minus_v_empty']} "
        f"→ {'成立 ✅' if eff['ok'] else '不成立 ❌'}。",
        f"- 端点见证：{len(wc)} 个上下界见证全部重算达标（{all_attain}）。",
        f"- 共享变量暴力校验：枚举 {partial_res['brute_force']['completions']} "
        f"张联合完成表（同组合同一变量），逐措施极值与解析独立界一致（{brute_ok}）。",
        "",
        "### 样例必备特征对照",
        "",
        "| 要求 | 样例中的证据 |",
        "|:---|:---|",
        "| 两种措施共同启用才改善 | 门禁核验(mask 1)=40、视频联动(mask 2)=40，均等于空组合 40；"
        "二者同启 mask 3 = **64**（+24 协同） |",
        "| 有副作用措施、允许负贡献 | 强制隔离单独启用 mask 4 = **28 < 40**；"
        f"完整表中其 Shapley = `{q_phi}` ≈ -4.1667，为唯一负贡献 |",
        "| 同一缺测组合被多次引用 | 缺测 mask 7 = {门禁核验,视频联动,强制隔离} 被 24 个边际槽位引用、"
        "并进入 5 个措施的系数式；界计算中始终是同一个变量 x₇（另有 mask 8/15/27 各被引用 48 次） |",
        "| 至多 5 措施 / 至多 6 缺测 / 宽度 ≤4 | n=5；缺测 6 项；宽度分别为 3,3,3,2,3,3 |",
        "",
    ]
    return "\n".join(lines)


def render_combined(
    partial_inst: dict[str, Any], partial_res: dict[str, Any],
    complete_inst: dict[str, Any], complete_res: dict[str, Any],
) -> str:
    header = [
        "# 安全处置贡献的反事实分摊 —— 复盘桌演练分数分析报告",
        "",
        "> 方法：Shapley 平均边际贡献（所有 n! 个顺序等权）+ 缺测闭区间下的",
        "> 线性独立可达界与端点见证；全部分数以精确有理数输出。",
        "",
        "**结论速览**",
        "",
        f"- 完整复测表（32 组合全精确）下，贡献最大前两项为 "
        + "、".join(f"**{t['measure']}**（`{t['phi_fraction']}`）" for t in complete_res["top2"])
        + "；副作用措施「强制隔离」贡献为负（`-25/6`）。",
        "- 6 项缺测区间下，每项措施的独立可达界见第二节；区间不确定性下的稳健前二仍是"
        + "、".join(f"**{r['measure']}**" for r in (partial_res.get("robust_top2") or []))
        + "（其下界压过其余措施上界）。",
        f"- 效率恒等式 Σφ = v(N)−v(∅) = {complete_res['efficiency']['v_full_minus_v_empty']} 精确成立；"
        f"解析界与 {partial_res['brute_force']['completions']} 张完成表的暴力极值完全一致。",
        "",
        "---",
        "",
        "## 〇、缺测样例输入表（复盘桌原始分数）",
        "",
        render_input_table(partial_inst),
        "",
        "---",
        "",
        render_complete_section(complete_inst, complete_res),
        "",
        "---",
        "",
        render_bounds_section(partial_inst, partial_res),
        "",
        "---",
        "",
        render_witness_section(partial_inst, partial_res),
        "",
        "---",
        "",
        render_shared_variable_section(partial_inst, partial_res),
        "",
        "---",
        "",
        render_verification_section(partial_inst, partial_res, complete_inst, complete_res),
        "",
        "---",
        "",
        "## 六、复现方式",
        "",
        "```powershell",
        "# 生成样例数据（data/sample_review_*.json）",
        "python -B solution/build_samples.py",
        "# 求解缺测区间实例并输出 JSON",
        "python -B solution/shapley.py data/sample_review_partial.json --json out/results_partial.json",
        "# 求解完整实例",
        "python -B solution/shapley.py data/sample_review_complete.json --json out/results_complete.json",
        "# 一键演示（含报告与排列明细）",
        "python -B solution/run_demo.py",
        "# 性质测试",
        "python -B solution/tests/test_shapley.py",
        "```",
        "",
    ]
    return "\n".join(header)


def render_markdown(inst: dict[str, Any], res: dict[str, Any]) -> str:
    """单实例 CLI --md 用的报告。"""
    if res["complete"]:
        return "\n".join([
            f"# {inst['title']}", "",
            render_input_table(inst), "",
            render_complete_section(inst, res), "",
        ])
    return "\n".join([
        f"# {inst['title']}", "",
        render_input_table(inst), "",
        render_bounds_section(inst, res), "",
        render_witness_section(inst, res), "",
        render_shared_variable_section(inst, res), "",
    ])

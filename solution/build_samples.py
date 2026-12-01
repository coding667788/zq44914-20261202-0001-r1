#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成复盘桌样例数据。

构造一个 n=5 的防护措施演练分数博弈，刻意满足题目要求的样例特征：

1. **两种措施共同启用才改善**：门禁核验(A, bit0) 与 视频联动(V, bit1)
   单独启用时分数都等于空组合基线 40（各自无改善），同时启用时
   v({A,V})=64（+24 的协同增益）。
2. **有副作用措施**：强制隔离(Q, bit2) 单独启用使分数降到 28（-12），
   完整博弈下其精确 Shapley 贡献为负。
3. **同一缺测组合被多次引用**：缺测集合含掩码 7 = {A,V,Q}，它在全部
   5! 个排列的边际槽位中被引用 24 次（并进入每个措施的线性分摊式），
   计算时始终复用同一个区间变量。

输出：
* data/sample_review_complete.json —— 32 个组合全部精确分（用于精确
  分数、前两项与效率恒等式校验）；
* data/sample_review_partial.json  —— 空/全组合及其余 25 个组合中
  26 个精确、6 个为整数闭区间（宽度 2~3，均 ≤4）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shapley import fraction_str, shapley_fractions  # noqa: E402

MEASURES = ["门禁核验", "视频联动", "强制隔离", "演练培训", "日志审计"]
N = len(MEASURES)

# 位掩码：A=1, V=2, Q=4, T=8, L=16
BASE = 40

# 单措施 intrinsic 增减（只要启用就计入）
MAIN = {
    0: 0,    # 门禁核验：单独无效果（需与视频联动配合）
    1: 0,    # 视频联动：单独无效果
    2: -12,  # 强制隔离：业务中断等副作用
    3: 7,    # 演练培训
    4: 5,    # 日志审计
}

# 成对协同/交互增益（两措施同时启用才计入）
PAIR = {
    (0, 1): 24,  # 门禁 + 视频：核心协同（共同启用才改善）
    (0, 2): 2,   # 门禁辅助隔离边界
    (0, 3): 2,   # 培训覆盖门禁流程
    (1, 4): 2,   # 视频 + 审计
    (2, 3): 4,   # 培训让隔离演练更顺
    (2, 4): 5,   # 审计让隔离范围更精准（对冲副作用）
    (3, 4): 3,   # 培训 + 审计相互强化
}

# 三措施交互增益
TRIPLE = {
    (0, 1, 4): 6,  # 门禁-视频协同被日志审计放大
    (0, 1, 3): 4,  # 门禁-视频协同被培训放大
    (2, 3, 4): 7,  # 隔离+培训+审计构成完整处置包
}

# 6 个缺测组合（掩码），其中 7={A,V,Q} 是被多次引用的关键缺测组合
MISSING_MASKS = [8, 7, 15, 28, 27, 22]
# 每个缺测区间相对真实值的 (lo_offset, hi_offset)，整数宽度 <= 4
INTERVAL_OFFSETS = {
    8: (-1, 2),    # [t-1, t+2]，宽 3
    7: (-2, 1),    # [t-2, t+1]，宽 3
    15: (-1, 2),
    28: (-1, 1),   # 宽 2
    27: (-2, 1),
    22: (-1, 2),
}


def coalition_value(mask: int) -> int:
    v = BASE
    for i in range(N):
        if mask & (1 << i):
            v += MAIN[i]
    for (i, j), gain in PAIR.items():
        if (mask & (1 << i)) and (mask & (1 << j)):
            v += gain
    for triple, gain in TRIPLE.items():
        if all(mask & (1 << i) for i in triple):
            v += gain
    return v


def build_table() -> dict[int, int]:
    return {m: coalition_value(m) for m in range(1 << N)}


def coalition_names(mask: int) -> str:
    names = [MEASURES[i] for i in range(N) if mask & (1 << i)]
    return "∅" if not names else "+".join(names)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)

    table = build_table()
    phi = shapley_fractions(N, table)

    print("全部 32 个组合的演练分数：")
    for m in range(1 << N):
        tag = "  <== 缺测" if m in MISSING_MASKS else ""
        print(f"  mask={m:>2} {format(m, f'0{N}b')} {coalition_names(m):<28} v={table[m]:>3}{tag}")

    print("\n完整博弈的精确 Shapley 贡献：")
    order = sorted(range(N), key=lambda i: phi[i], reverse=True)
    for rank, i in enumerate(order, 1):
        print(f"  #{rank} {MEASURES[i]:<6} phi = {fraction_str(phi[i]):<8} "
              f"≈ {float(phi[i]):.4f}{'  [负贡献/副作用]' if phi[i] < 0 else ''}")
    total = sum(phi, __import__("fractions").Fraction(0))
    print(f"  贡献和 = {fraction_str(total)}；v(全)-v(空) = {table[(1<<N)-1] - table[0]}")

    # ---- 完整实例 ----
    complete = {
        "title": "复盘桌防护措施组合演练分数（完整复测表，n=5）",
        "measures": MEASURES,
        "key_convention": "scores 的键是十进制位掩码；第 i 位(值 2^i)对应 measures[i]；"
                          "例如 3={门禁核验,视频联动}，31=全组合。",
        "score_note": "整数演练分，越高越好；由主效应+成对协同+三措施交互构造。",
        "scores": {str(m): table[m] for m in range(1 << N)},
    }
    (data_dir / "sample_review_complete.json").write_text(
        json.dumps(complete, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 缺测区间实例 ----
    scores: dict[str, int | list[int]] = {}
    intervals_info = {}
    for m in range(1 << N):
        if m in MISSING_MASKS:
            lo_off, hi_off = INTERVAL_OFFSETS[m]
            lo, hi = table[m] + lo_off, table[m] + hi_off
            assert lo <= table[m] <= hi
            assert hi - lo <= 4
            scores[str(m)] = [lo, hi]
            intervals_info[m] = (lo, hi)
        else:
            scores[str(m)] = table[m]

    partial = {
        "title": "复盘桌防护措施组合演练分数（缺测区间样例，n=5，6 项缺测）",
        "measures": MEASURES,
        "key_convention": complete["key_convention"],
        "score_note": "整数演练分，越高越好；精确值为整数，缺测组合只给整数闭区间 [lo,hi]。",
        "missing_design": {
            "synergy_pair_known": {
                "mask": 3,
                "coalition": "门禁核验+视频联动",
                "singleton_values": {"mask1_门禁核验": table[1], "mask2_视频联动": table[2]},
                "joint_value": table[3],
                "note": "两个单措施组合均等于空组合基线 40，共同启用为 64，体现共同启用才改善。",
            },
            "side_effect_known": {
                "mask": 4,
                "coalition": "强制隔离",
                "value": table[4],
                "empty_value": table[0],
                "note": "副作用措施单独启用使分数 40->28；完整表中其 Shapley 为负。",
            },
            "reused_missing_combo": {
                "mask": 7,
                "coalition": "门禁核验+视频联动+强制隔离",
                "interval": list(intervals_info[7]),
                "note": "同一缺测组合在 5! 排列的边际槽位中被引用 24 次，"
                        "并出现在每个措施的加权边际式中；计算全程复用同一变量。",
            },
        },
        "scores": scores,
    }
    (data_dir / "sample_review_partial.json").write_text(
        json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n已写入 {data_dir / 'sample_review_complete.json'}")
    print(f"已写入 {data_dir / 'sample_review_partial.json'}")
    print("缺测区间：")
    for m in MISSING_MASKS:
        lo, hi = intervals_info[m]
        print(f"  mask={m:>2} {coalition_names(m):<26} 真值={table[m]:>3} 区间=[{lo},{hi}] 宽={hi-lo}")


if __name__ == "__main__":
    main()

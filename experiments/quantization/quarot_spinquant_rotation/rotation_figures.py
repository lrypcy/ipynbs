"""三张自画 SVG：QuaRot 旋转布局 / FHT 蝶形网络 / Cayley+STE 数据流。

配图对应文章 https://lrypcy.github.io/2026/08/24/ptq-07-quarot-spinquant/ 的 §2.3、§2.2、§3.2。
字体 PingFang SC，SVG 带固有 width/height。图内数学记号用 tspan baseline-shift
显式排下标 / 上标：SVG 以 <img> 加载时 MathJax 不进入图片文档，
字面量 `R_1` 只会显示成普通字符。

运行：python3 rotation_figures.py
输出：figures/fig1_quarot_rotation_layout.svg
      figures/fig2_fht_butterfly.svg
      figures/fig3_cayley_ste_flow.svg
"""

import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FONT = "PingFang SC, Helvetica, Arial, sans-serif"
INK = "#1f2937"
MUTED = "#6b7280"
GRID = "#e5e7eb"
RED = "#dc2626"      # 在线旋转 / 不可吸收
BLUE = "#2563eb"     # 离线吸收
PURPLE = "#7c3aed"   # 可学习参数
TEAL = "#0f766e"     # 补偿 / 等价
AMBER = "#b45309"    # 量化 / STE
BLUE_BG = "#eff6ff"
RED_BG = "#fef2f2"
PURPLE_BG = "#f5f3ff"
TEAL_BG = "#f0fdfa"
AMBER_BG = "#fffbeb"


def head(w, h, title, sub=""):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="{FONT}">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
            f'<text x="28" y="34" font-size="20" font-weight="600" fill="{INK}">{title}</text>',
            f'<text x="28" y="56" font-size="12.5" fill="{MUTED}">{sub}</text>']


def txt(x, y, s, size=12, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def sub(s):
    return f'<tspan baseline-shift="sub" dy="-0.16em" font-size="0.72em">{s}</tspan>'


def sup(s):
    return f'<tspan baseline-shift="super" font-size="0.72em">{s}</tspan>'


def line(x1, y1, x2, y2, color=GRID, width=1.3, dash="", arrow=False):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    marker = ' marker-end="url(#arrow)"' if arrow else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}"{d}{marker}/>')


def arrowdef():
    return ('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            '<path d="M 0 0 L 10 5 L 0 10 z" fill="context-stroke"/></marker></defs>')


def rect(x, y, w, h, fill, stroke="none", dash="", rx=5, sw=1.4):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    s = f' stroke="{stroke}" stroke-width="{sw}"{d}' if stroke != "none" else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}"{s}/>')


def legend(o, items, y, x0=28):
    for i, (label, color) in enumerate(items):
        x = x0 + i * 210
        o.append(rect(x, y - 10, 13, 13, color))
        o.append(txt(x + 19, y + 1, label, 11.5, MUTED))


# ---------------------------------------------------------------- 图 1：QuaRot 旋转布局
def fig1():
    W, H = 1040, 560
    o = head(W, H, "QuaRot：一个 block 内的旋转布局",
             "红色＝在线旋转（FHT，必须实时算）　蓝色＝离线吸收进权重（推理零成本）　虚线框＝残差流同坐标系")
    o.append(arrowdef())

    # 左列：残差主干
    rx = 60
    o.append(rect(rx, 95, 175, 400, "#f8fafc", GRID, "5,4", 8))
    o.append(txt(rx + 87, 118, "残差流（旋转空间）", 12, MUTED, "middle", "600"))
    # z 输入
    o.append(rect(rx + 22, 145, 130, 44, BLUE_BG, BLUE))
    o.append(txt(rx + 87, 166, "z（上一 block 输出）", 11.5, BLUE, "middle"))
    o.append(txt(rx + 87, 180, "已旋转", 10.5, MUTED, "middle"))
    # 在线 H1
    o.append(rect(rx + 22, 228, 130, 50, RED_BG, RED))
    o.append(txt(rx + 87, 250, "① 在线 " + "H" + sub("1"), 12.5, RED, "middle", "600"))
    o.append(txt(rx + 87, 267, "FHT, O(d log d)", 10.5, MUTED, "middle"))
    o.append(line(rx + 87, 189, rx + 87, 226, RED, 1.6, arrow=True))
    # H2/H3 处残差
    o.append(rect(rx + 22, 330, 130, 44, RED_BG, RED))
    o.append(txt(rx + 87, 351, "② 在线 " + "H" + sub("2"), 11.5, RED, "middle"))
    o.append(txt(rx + 87, 365, "attn 输出前", 10.5, MUTED, "middle"))
    o.append(rect(rx + 22, 425, 130, 44, RED_BG, RED))
    o.append(txt(rx + 87, 446, "③ 在线 " + "H" + sub("3"), 11.5, RED, "middle"))
    o.append(txt(rx + 87, 460, "MLP 输出前", 10.5, MUTED, "middle"))

    # 中列：两个分支
    bx = 285
    # RMSNorm / LN
    o.append(rect(bx, 150, 130, 42, "#f8fafc", GRID))
    o.append(txt(bx + 65, 176, "RMSNorm", 12, INK, "middle"))
    o.append(line(rx + 152, 253, bx, 171, GRID, 1.4, arrow=True))
    o.append(txt(bx + 155, 165, "α 吸收进后续权重 W", 10.5, TEAL))

    # Attention 分支
    o.append(rect(bx + 175, 120, 250, 150, "#f8fafc", GRID, "4,4", 8))
    o.append(txt(bx + 300, 143, "Attention 分支", 12.5, INK, "middle", "600"))
    o.append(rect(bx + 195, 158, 210, 38, BLUE_BG, BLUE))
    o.append(txt(bx + 300, 182, "Q/K/V 投影：W′ = " + "H" + sub("1") + "·W（吸收）", 11, BLUE, "middle"))
    o.append(rect(bx + 195, 205, 210, 38, TEAL_BG, TEAL))
    o.append(txt(bx + 300, 229, "softmax(QK" + sup("T") + ") 旋转不变", 11, TEAL, "middle"))
    o.append(rect(bx + 195, 252, 210, 38, BLUE_BG, BLUE))
    o.append(txt(bx + 300, 276, "W_O 投影（已吸收 H₂）", 11, BLUE, "middle"))
    o.append(line(bx + 130, 171, bx + 175, 177, GRID, 1.3, arrow=True))

    # MLP 分支
    o.append(rect(bx + 175, 305, 250, 170, "#f8fafc", GRID, "4,4", 8))
    o.append(txt(bx + 300, 328, "MLP 分支", 12.5, INK, "middle", "600"))
    o.append(rect(bx + 195, 343, 210, 38, BLUE_BG, BLUE))
    o.append(txt(bx + 300, 367, "up/gate 投影：W′ = " + "H" + sub("1") + "·W（吸收）", 11, BLUE, "middle"))
    o.append(rect(bx + 195, 390, 210, 38, "#f8fafc", GRID))
    o.append(txt(bx + 300, 414, "SiLU 激活（逐元素）", 11, INK, "middle"))
    o.append(rect(bx + 195, 437, 210, 38, BLUE_BG, BLUE))
    o.append(txt(bx + 300, 461, "W_down 投影（已吸收 H₃）", 11, BLUE, "middle"))
    o.append(line(bx + 130, 171, bx + 175, 362, GRID, 1.3, arrow=True))

    # 残差加
    o.append(rect(790, 350, 200, 70, "#f8fafc", GRID))
    o.append(txt(890, 378, "⊕ 残差相加", 13, INK, "middle", "600"))
    o.append(txt(890, 400, "同坐标系才合法", 11, MUTED, "middle"))
    o.append(line(bx + 425, 270, 790, 370, RED, 1.4, arrow=True))
    o.append(line(bx + 425, 455, 790, 402, RED, 1.4, arrow=True))
    o.append(line(rx + 152, 352, 790, 352, GRID, 1.2, "6,4"))
    o.append(line(rx + 152, 447, 790, 418, GRID, 1.2, "6,4"))

    # 底部说明
    o.append(rect(60, 512, 920, 38, AMBER_BG, AMBER, "4,4"))
    o.append(txt(75, 536, "每 block 恰好 3 次在线 FHT（H₁ 输入 + H₂ attn 输出 + H₃ MLP 输出）；7 个线性层权重全部被旋转覆盖，不引入新参数。",
                 11.5, AMBER))
    legend(o, [("在线旋转（FHT）", RED), ("离线吸收进权重", BLUE),
               ("等价 / 补偿", TEAL), ("量化 / STE", AMBER)], 90, 60)
    o.append("</svg>")
    (OUT / "fig1_quarot_rotation_layout.svg").write_text("\n".join(o), encoding="utf-8")


# ---------------------------------------------------------------- 图 2：FHT 蝶形
def fig2():
    W, H = 1040, 520
    o = head(W, H, "FHT：4 维 Hadamard 的蝶形计算",
             "两轮蝶形，每轮 4 次加/减，全程无乘法；最后除以 √4 = 2 归一化")
    o.append(arrowdef())

    lanes = [("a", 130), ("b", 210), ("c", 290), ("d", 370)]
    # 输入
    o.append(txt(70, 92, "输入 x", 13, INK, "middle", "600"))
    for label, y in lanes:
        o.append(rect(95, y - 20, 70, 40, "#f8fafc", GRID))
        o.append(txt(130, y + 6, label, 15, INK, "middle"))

    # 第 1 轮
    o.append(txt(280, 92, "第 1 轮（span=1）", 13, BLUE, "middle", "600"))
    r1 = [("a+b", 130), ("a−b", 210), ("c+d", 290), ("c−d", 370)]
    for i, ((label, y), (v, vy)) in enumerate(zip(lanes, r1)):
        o.append(line(165, y, 250, vy, BLUE, 1.5, arrow=True))
        mate_y = lanes[i ^ 1][1]
        o.append(line(165, mate_y, 250, vy, GRID, 1.1, "4,3"))
    for v, vy in r1:
        o.append(rect(250, vy - 20, 95, 40, BLUE_BG, BLUE))
        o.append(txt(297, vy + 6, v, 13, BLUE, "middle"))

    # 第 2 轮
    o.append(txt(500, 92, "第 2 轮（span=2）", 13, TEAL, "middle", "600"))
    r2 = [(("a+b+c+d"), 130), (("a+b−c−d"), 210), (("a−b+c−d"), 290), (("a−b−c+d"), 370)]
    for i, ((_, vy0), (v, vy)) in enumerate(zip(r1, r2)):
        o.append(line(345, vy0, 440, vy, TEAL, 1.5, arrow=True))
        mate_y = r1[i ^ 2][1]
        o.append(line(345, mate_y, 440, vy, GRID, 1.1, "4,3"))
    for v, vy in r2:
        o.append(rect(440, vy - 20, 130, 40, TEAL_BG, TEAL))
        o.append(txt(505, vy + 6, v, 12.5, TEAL, "middle"))

    # 归一化
    o.append(txt(655, 92, "归一化（÷2）", 13, PURPLE, "middle", "600"))
    for v, vy in r2:
        o.append(line(570, vy, 640, vy, PURPLE, 1.5, arrow=True))
        o.append(txt(605, vy - 8, "÷2", 11, PURPLE, "middle"))
        o.append(rect(640, vy - 20, 150, 40, PURPLE_BG, PURPLE))
        o.append(txt(715, vy + 6, "H" + sub("4") + "x 的对应分量", 11.5, PURPLE, "middle"))

    # 右下：公式与复杂度
    o.append(rect(820, 120, 195, 300, "#f8fafc", GRID))
    o.append(txt(835, 150, "为什么快？", 13, INK, "600"))
    o.append(txt(835, 180, "每轮 n/2 次蝶形", 11.5, MUTED))
    o.append(txt(835, 202, "共 log" + sub("2") + " n 轮", 11.5, MUTED))
    o.append(txt(835, 230, "T(n) = 2T(n/2) + O(n)", 11.5, INK))
    o.append(txt(835, 252, "= O(n log n)", 12, BLUE, weight="600"))
    o.append(txt(835, 285, "n=4096：", 11.5, MUTED))
    o.append(txt(835, 307, "直接乘 ≈ 1.7×10" + sup("7"), 11.5, INK))
    o.append(txt(835, 329, "FHT ≈ 2.5×10" + sup("4"), 11.5, BLUE, weight="600"))
    o.append(txt(835, 360, "只有加减，无乘法", 11.5, TEAL, weight="600"))
    o.append(txt(835, 385, "H 对称自逆：", 11.5, MUTED))
    o.append(txt(835, 407, "H" + sup("T") + " = H, H" + sup("−1") + " = H", 12, PURPLE))

    o.append(rect(60, 468, 955, 36, AMBER_BG, AMBER, "4,4"))
    o.append(txt(75, 492, "归一化因子 1/√n 不可省：否则 H·H = nI 而非 I。维度非 2 的幂时无原生 FHT，需 padding 或块对角 Hadamard。",
                 11.5, AMBER))
    o.append("</svg>")
    (OUT / "fig2_fht_butterfly.svg").write_text("\n".join(o), encoding="utf-8")


# ---------------------------------------------------------------- 图 3：Cayley + STE 数据流
def fig3():
    W, H = 1080, 520
    o = head(W, H, "SpinQuant：Cayley SGD + STE 的训练闭环",
             "只有可吸收的 R₁ / R₂ 参与学习；在线的 R₃ / R₄ 保持 Hadamard，不进优化闭环")
    o.append(arrowdef())

    # 上排：前向
    y = 150
    nodes = [(40, "校准数据 X", "#f8fafc", GRID, INK),
             (200, "旋转 R" + sub("1") + ", R" + sub("2"), PURPLE_BG, PURPLE, PURPLE),
             (380, "Fake Quant", AMBER_BG, AMBER, AMBER),
             (560, "量化前向", AMBER_BG, AMBER, AMBER),
             (740, "量化损失 L" + sub("Q"), RED_BG, RED, RED)]
    for x, label, bg, stroke, fg in nodes:
        o.append(rect(x, y, 155, 62, bg, stroke))
        o.append(txt(x + 77, y + 38, label, 12.5, fg, "middle", "600"))
    for x1, x2 in zip([195, 355, 535, 715], [200, 380, 560, 740]):
        o.append(line(x1, y + 31, x2, y + 31, INK, 1.5, arrow=True))
    o.append(txt(150, 128, "Forward：真量化", 11.5, MUTED))

    # 下排：反向与更新（从右往左：损失 → STE → 投影 → Cayley → 新 R）
    y2 = 320
    nodes2 = [(740, "STE 反向", AMBER_BG, AMBER, AMBER),
              (560, "梯度投影 Ŷ−Ŷ" + sup("T"), PURPLE_BG, PURPLE, PURPLE),
              (380, "Cayley 更新 ΔR", PURPLE_BG, PURPLE, PURPLE),
              (200, "新正交矩阵 R′", BLUE_BG, BLUE, BLUE)]
    for x, label, bg, stroke, fg in nodes2:
        o.append(rect(x, y2, 155, 62, bg, stroke))
        o.append(txt(x + 77, y2 + 38, label, 12.5, fg, "middle", "600"))
    # 箭头由右向左：每个节点的左边界 → 下一个节点的右边界
    for left_node_x, right_node_x in zip([560, 380, 200], [740, 560, 380]):
        o.append(line(right_node_x, y2 + 31, left_node_x + 155, y2 + 31, INK, 1.5, arrow=True))
    # 上排损失 → 下排 STE（竖直向下）
    o.append(line(817, y + 62, 817, y2, RED, 1.6, arrow=True))
    o.append(txt(150, 298, "Backward + Optimizer：梯度近似 + 流形更新（从右往左）", 11.5, MUTED))

    # 闭环：新 R′ 回到上排的旋转节点（竖直向上）
    o.append(line(277, y2, 277, y + 62, TEAL, 1.8, arrow=True))
    o.append(txt(115, 265, "R′ → R 迭代", 11.5, TEAL, "middle"))

    # 右侧：三件事的分工
    x3 = 925
    o.append(rect(x3, 120, 140, 265, "#f8fafc", GRID))
    o.append(txt(x3 + 70, 150, "三者分工", 13, INK, "middle", "600"))
    o.append(txt(x3 + 15, 185, "量化", 11.5, AMBER, weight="600"))
    o.append(txt(x3 + 15, 204, "制造优化目标", 10.5, MUTED))
    o.append(txt(x3 + 15, 240, "STE", 11.5, AMBER, weight="600"))
    o.append(txt(x3 + 15, 259, "让目标可导", 10.5, MUTED))
    o.append(txt(x3 + 15, 295, "Cayley", 11.5, PURPLE, weight="600"))
    o.append(txt(x3 + 15, 314, "更新不越出", 10.5, MUTED))
    o.append(txt(x3 + 15, 330, "正交约束", 10.5, MUTED))
    o.append(txt(x3 + 15, 366, "RᵀR = I", 12, BLUE, weight="600"))

    # 底部公式
    o.append(rect(60, 425, 1005, 72, "#f8fafc", GRID))
    o.append(txt(80, 454, "ΔR(Y) = (I − αY/2)" + sup("−1") + "(I + αY/2)，Y = Ŷ − Ŷ" + sup("T") + "（反对称）", 13, INK))
    o.append(txt(80, 482, "因 C = I − αY/2 与 D = C" + sup("T") + " 可交换，(ΔR)" + sup("T") + "ΔR = D" + sup("−1") + "C·C" + sup("−1") + "D = I —— 每步更新后 R 仍在 Stiefel 流形上。",
                 11.5, MUTED))
    o.append("</svg>")
    (OUT / "fig3_cayley_ste_flow.svg").write_text("\n".join(o), encoding="utf-8")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    for p in sorted(OUT.glob("fig[123]_*.svg")):
        print(f"[OK] {p.relative_to(HERE)}  ({p.stat().st_size} bytes)")

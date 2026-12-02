"""从真实 Python 源码生成短片段、章末完整代码和本地图示。"""

from pathlib import Path
import ast
from html import escape
import json
import re
import textwrap

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "examples/part_b"
MANIFEST = Path(__file__).with_name("snippets.json")


def source_path(source):
    """兼容原 Part B 相对路径与 @/ 开头的仓库路径。"""
    return ROOT / source[2:] if source.startswith("@/") else BASE / source


def source_label(source):
    return source[2:] if source.startswith("@/") else source


def extract(spec):
    """按 AST 节点选取完整语句，避免手工复制导致片段漂移。"""
    source = source_path(spec["source"]).read_text()
    lines = source.splitlines(keepends=True)
    node = ast.parse(source)
    for name in spec["node"].split("."):
        if name == "loop":
            node = next(x for x in node.body if isinstance(x, ast.For))
        elif name == "with_last":
            node = [x for x in node.body if isinstance(x, ast.With)][-1]
        elif name == "with":
            node = next(x for x in node.body if isinstance(x, ast.With))
        else:
            node = next(x for x in node.body if getattr(x, "name", "") == name)
    if "start" in spec or "stop" in spec:
        body = node.body

        def find(prefix, begin=0):
            for i in range(begin, len(body)):
                line = lines[body[i].lineno - 1].strip()
                if line.startswith(prefix):
                    return i
            raise ValueError(
                f"{spec['source']} {spec['node']}: missing {prefix}"
            )

        first = find(spec["start"]) if "start" in spec else 0
        last = find(spec["stop"], first + 1) if "stop" in spec else len(body)
        start, end = body[first].lineno - 1, body[last - 1].end_lineno
    else:
        start, end = node.lineno - 1, node.end_lineno
    # 紧挨语句的解释也是源码的一部分；保留它，去掉外围函数缩进。
    while start and lines[start - 1].lstrip().startswith("#"):
        start -= 1
    return textwrap.dedent("".join(lines[start:end])).rstrip() + "\n"


def diagram(n, title, flow):
    """所有图为可缩放 SVG；附带纯文字描述以便辅助阅读。"""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 460" role="img" aria-labelledby="t d">',
        '<title id="t">'
        + escape(title)
        + '</title><desc id="d">'
        + escape("；".join(flow))
        + "</desc>",
        '<rect width="760" height="460" fill="#fff"/>',
        '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#777"/></marker></defs>',
        '<g font-family="sans-serif" fill="#222">',
    ]

    def text(x, y, t, size=18, color="#222"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="middle">{escape(t)}</text>'
        )

    def box(x, y, w, h, label, color="#0072B2"):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="#f6f7f9" stroke="{color}" stroke-width="2"/>'
        )
        text(x + w / 2, y + h / 2 + 6, label)

    def arrow(x, y, xx, yy, color="#777", dash=False, marker="a"):
        style = ' stroke-dasharray="6 4"' if dash else ""
        svg.append(
            f'<path d="M{x} {y}L{xx} {yy}" stroke="{color}" stroke-width="2"{style} marker-end="url(#{marker})"/>'
        )

    text(380, 30, title, 20)
    if n == 29:
        # 一份存储，三个视图：只改 shape / stride / offset，不复制数据。
        text(68, 96, "一份存储", 16)
        text(388, 60, "存储位置 0…5", 14, "#555")
        for i in range(6):
            box(130 + i * 86, 70, 70, 40, str(i), "#777")
        colors = ["#0072B2", "#009E73", "#B37A00"]
        views = [
            (40, "x", [[0, 1, 2], [3, 4, 5]], "shape=[2,3]  stride=[3,1]", "offset=0"),
            (300, "x.T", [[0, 3], [1, 4], [2, 5]], "shape=[3,2]  stride=[1,3]", "offset=0"),
            (530, "x[:,1:]", [[1, 2], [4, 5]], "shape=[2,2]  stride=[3,1]", "offset=1"),
        ]
        for x0, name, grid, meta, offset in views:
            width = 56 * len(grid[0]) - 4
            text(x0 + width / 2, 188, name, 17)
            for r, row in enumerate(grid):
                for c, value in enumerate(row):
                    box(x0 + c * 56, 200 + r * 42, 52, 36, str(value), colors[r % 3])
            text(x0 + width / 2, 342, meta, 14)
            text(x0 + width / 2, 362, offset, 14)
        # 每个视图只画一个格子回指存储：位置 = offset + i·stride[0] + j·stride[1]。
        # 算式放在各视图下方，避免与箭头相交。
        arrow(122, 198, 248, 113, "#0072B2")
        text(122, 384, "(0,1)：0+0·3+1·1=1", 13, "#0072B2")
        arrow(382, 198, 423, 113, "#009E73")
        text(354, 384, "(0,1)：0+0·1+1·3=3", 13, "#009E73")
        arrow(556, 198, 270, 113, "#B37A00")
        text(584, 384, "(0,0)：1+0·3+0·1=1", 13, "#B37A00")
        text(380, 412, "位置 = offset + i·stride[0] + j·stride[1]；转置和切片都不复制数据", 15)
    elif n in (28, 58):
        # 具体坐标网格，而不是只有算子名称的方框。
        text(180, 75, "输入：按行排列")
        text(565, 75, "输出：转置 x.T" if n == 28 else "输出：观察坐标来源")
        rows, cols = (4, 4) if n == 58 else (2, 3)
        outrows, outcols = (4, 4) if n == 58 else (3, 2)
        for row in range(rows):
            for col in range(cols):
                value = row * cols + col
                box(
                    45 + col * 67,
                    100 + row * 52,
                    60,
                    44,
                    str(value),
                    ["#0072B2", "#009E73", "#B37A00", "#8250df"][row % 4],
                )
        for row in range(outrows):
            for col in range(outcols):
                value = (col * cols + row) if n != 58 else col * 4 + row
                box(
                    440 + col * 67,
                    100 + row * 52,
                    60,
                    44,
                    str(value),
                    ["#0072B2", "#009E73", "#B37A00", "#8250df"][col % 4],
                )
        arrow(335, 170, 420, 170)
        if n == 28:
            text(378, 160, "x.T", 15)
        note_y = 338 if n == 58 else 310
        text(380, note_y, "颜色标记来源；数字重排不等于学习新的权重", 16)
        if n == 58:
            text(380, note_y + 34, "图示为头块编号；每个头块内部仍保留自己的坐标", 16)
        else:
            text(380, 345, "右图是转置；reshape(3,2) 得到的是 [[0,1],[2,3],[4,5]]，见图 2.1-1", 16)
    elif n == 33:
        for row in range(4):
            for col in range(4):
                box(60 + col * 55, 85 + row * 55, 49, 49, str(int(row >= 2)))
        svg.append(
            '<rect x="57" y="82" width="165" height="165" fill="none" stroke="#B37A00" stroke-width="4"/>'
        )
        box(350, 135, 150, 80, "3×3 核", "#B37A00")
        arrow(290, 170, 345, 170)
        arrow(505, 170, 555, 170)
        for row in range(2):
            for col in range(2):
                box(565 + col * 65, 110 + row * 65, 55, 55, "3", "#009E73")
        text(380, 345, "同一个核移动到四个有效窗口；每个窗口做一次点积", 18)
    elif n in (35, 49):
        for i in range(4):
            box(
                35 + i * 180,
                135,
                145,
                70,
                "Fθ" if n == 49 else f"h{i}",
                "#B37A00",
            )
            if i < 3:
                arrow(182 + i * 180, 170, 210 + i * 180, 170)
            text(
                108 + i * 180,
                250,
                "初始状态" if i == 0 and n != 49 else "同一参数 θ",
                16,
            )
        text(
            380,
            335,
            (
                "循环深度：同一位置再加工"
                if n == 49
                else "时间展开：读入下一个事件"
            ),
            19,
        )
        text(380, 375, "共享参数收集每次使用位置的梯度；共享不等于免费计算", 16)
    elif n == 36:
        # 长度 [5,3,1]：补齐 → pack → 按末位置读状态 → 有效 token 平均。
        lens = [5, 3, 1]

        def grid(x0, y0, mark_last=False):
            for r, length in enumerate(lens):
                for t in range(5):
                    x, y = x0 + t * 26, y0 + r * 30
                    valid = t < length
                    svg.append(
                        f'<rect x="{x}" y="{y}" width="22" height="24" rx="3" '
                        f'fill="{"#e8f1f8" if valid else "#e4e4e4"}" '
                        f'stroke="{"#0072B2" if valid else "#999"}" '
                        f'stroke-width="{3 if mark_last and t == length - 1 else 1.5}"/>'
                    )
                    if not valid:
                        text(x + 11, y + 16, "pad", 9, "#666")

        text(105, 70, "A 补齐 [3,5,2]", 15)
        for r, length in enumerate(lens):
            text(30, 102 + r * 30, f"len={length}", 12, "#555")
        for t in range(5):
            text(70 + t * 26, 180, f"t={t}", 11, "#555")
        grid(59, 85)
        text(120, 205, "有效 9 格 / 矩形 15 格", 13, "#555")
        arrow(190, 125, 215, 125)
        text(285, 70, "B pack", 15)
        for t, size in enumerate([3, 2, 2, 1, 1]):
            svg.append(
                f'<rect x="{232 + t * 22}" y="{170 - size * 26}" width="18" '
                f'height="{size * 26}" fill="#0072B2" fill-opacity="0.75"/>'
            )
        text(285, 190, "batch_sizes=[3,2,2,1,1]", 12, "#555")
        text(285, 205, "data 9 行", 12, "#555")
        arrow(350, 125, 375, 125)
        text(450, 70, "C 按末位置读 h_n", 15)
        grid(385, 85, mark_last=True)
        svg.append(
            '<rect x="487" y="81" width="30" height="92" fill="none" '
            'stroke="#D55E00" stroke-width="2" stroke-dasharray="5 3"/>'
        )
        text(450, 195, "短序列的最后一列不是末状态", 12, "#D55E00")
        arrow(530, 125, 555, 125)
        text(655, 70, "D 损失分母", 15)
        text(655, 105, "÷9 有效 token：0.815", 13)
        text(655, 122, "（权重 5/9, 3/9, 1/9）", 12, "#555")
        text(655, 150, "逐句平均：0.803", 13)
        text(655, 167, "（每句 1/3）", 12, "#555")
        text(655, 195, "÷15 矩形：0.776", 13, "#D55E00")
        text(655, 212, "pad 输出补 0，仍有偏置损失 0.716", 11, "#555")
        text(380, 300, "pack 只让有效位置进入 GRU；最终状态与损失都按长度取", 17)
        text(380, 345, "教学设定：GRU(2,4)，seed 7，长度 [5,3,1]", 15, "#555")
    elif n == 34:
        # 主支路与捷径并行：二者只在形状和位置上对齐，计算并不相同。
        text(380, 64, "y = ReLU(F(x) + W_s x)", 17, "#555")
        box(20, 196, 120, 64, "x：B×4×8×8")
        box(178, 92, 170, 56, "3×3，s=2，4→8", "#B37A00")
        box(372, 92, 80, 56, "ReLU", "#B37A00")
        box(476, 92, 150, 56, "3×3，s=1，8→8", "#B37A00")
        text(400, 176, "F(x)：每格看 7×7 输入，输出 B×8×4×4", 15, "#555")
        svg.append(
            '<rect x="250" y="300" width="300" height="56" rx="7" fill="#f6f7f9" stroke="#B37A00" stroke-width="2" stroke-dasharray="7 5"/>'
        )
        text(400, 334, "W_s：1×1，s=2，4→8")
        text(370, 386, "W_s x：B×8×4×4，只读 (2i,2j)，3/4 输入不进入", 15, "#555")
        arrow(140, 215, 176, 125)
        arrow(348, 120, 370, 120)
        arrow(452, 120, 474, 120)
        arrow(140, 240, 248, 322)
        svg.append(
            '<circle cx="640" cy="228" r="24" fill="#f6f7f9" stroke="#555" stroke-width="2"/>'
        )
        text(640, 236, "+", 26)
        text(708, 233, "逐坐标", 15, "#555")
        text(708, 252, "相加", 15, "#555")
        arrow(610, 150, 630, 205)
        arrow(550, 322, 624, 248)
        box(545, 380, 205, 34, "", "#009E73")
        text(647, 402, "ReLU → 池化 → Linear(8→2)", 14)
        arrow(640, 252, 640, 376)
    elif n == 41:
        for row in range(4):
            for col in range(4):
                color = "#0072B2" if col <= row else "#bbb"
                box(
                    220 + col * 72,
                    90 + row * 60,
                    65,
                    50,
                    "可读" if col <= row else "0",
                    color,
                )
        text(380, 365, "行是查询，列是键；上三角的未来位置被屏蔽", 18)
        text(380, 405, "先屏蔽分数，再按行 softmax，最后读取 V", 17)
    elif n == 46:
        o, g = "#B37A00", "#009E73"
        text(195, 72, "训练（Algorithm 1）", 18, o)
        box(30, 88, 330, 52, "x0~数据，t~U{1..T}，ε~N(0,I)", o)
        box(30, 168, 330, 52, "xt=√ᾱt x0+√(1−ᾱt) ε（一次采到）", o)
        box(30, 248, 330, 52, "εθ(xt, t)", o)
        box(30, 328, 330, 52, "损失 ‖ε − εθ‖²", o)
        arrow(195, 140, 195, 166)
        arrow(195, 220, 195, 246)
        arrow(195, 300, 195, 326)
        svg.append('<path d="M30 354C4 354 4 274 28 274" fill="none" stroke="#777" stroke-width="2" stroke-dasharray="6 4" marker-end="url(#a)"/>')
        text(60, 318, "更新 θ", 14, "#555")
        text(565, 72, "采样（Algorithm 2）", 18, g)
        box(400, 88, 330, 52, "xT~N(0,I)（不含 x0）", g)
        box(400, 168, 330, 62, "μθ=(xt−βt/√(1−ᾱt)·εθ)/√αt", g)
        box(400, 258, 330, 52, "xt−1=μθ+σt z（t=1 时 z=0）", g)
        arrow(565, 140, 565, 166)
        arrow(565, 230, 565, 256)
        svg.append('<path d="M730 284C756 284 756 199 732 199" fill="none" stroke="#777" stroke-width="2" marker-end="url(#a)"/>')
        text(565, 340, "循环 t=T…1，最后输出 x0", 16, "#555")
        text(565, 368, "代码下标 0 即论文 t=1；完整循环见 2.21", 15, "#555")
        svg.append('<path d="M360 274L400 199" stroke="#999" stroke-width="2" stroke-dasharray="5 4"/>')
        text(380, 410, "两个循环只共享同一个 εθ（参数 θ）", 16, "#555")
    elif n == 45:
        box(50, 100, 180, 65, "浅层：高分辨率")
        box(270, 225, 210, 65, "深层：低分辨率", "#B37A00")
        box(530, 100, 180, 65, "恢复：高分辨率", "#009E73")
        arrow(230, 165, 300, 225)
        arrow(480, 225, 570, 165)
        arrow(235, 130, 525, 130)
        text(380, 95, "skip：保留浅层细节", 17)
        text(380, 350, "拼接通道后再融合；并非逐坐标相加", 18)
    elif n == 39:
        box(60, 100, 150, 65, "噪声 z")
        box(300, 100, 150, 65, "生成器 G")
        box(550, 100, 150, 65, "判别器 D")
        arrow(215, 130, 295, 130)
        arrow(455, 130, 545, 130)
        box(110, 245, 250, 70, "D 步：fake.detach()", "#B37A00")
        box(405, 245, 250, 70, "G 步：穿过冻结的 D", "#009E73")
        text(380, 380, "更新谁与允许梯度穿过谁，是两件不同的事", 18)
    elif n == 38:
        # 实线为前向计算，朱红虚线为梯度回传；ε 与参数无关，不接收梯度。
        svg.append(
            '<defs><marker id="g" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#D55E00"/></marker></defs>'
        )
        red = "#D55E00"

        def grad(x, y, xx, yy):
            arrow(x, y, xx, yy, red, dash=True, marker="g")

        def node(cx, cy, label):
            svg.append(
                f'<circle cx="{cx}" cy="{cy}" r="14" fill="#f6f7f9" stroke="#555" stroke-width="2"/>'
            )
            text(cx, cy + 6, label, 18)

        text(380, 58, "实线：前向计算　　朱红虚线：梯度回传", 14, "#555")
        box(20, 170, 50, 60, "x", "#555")
        box(95, 150, 95, 100, "编码器")
        box(215, 78, 80, 44, "μ")
        box(215, 178, 80, 44, "log σ²")
        box(335, 178, 85, 44, "exp(½·)")
        box(440, 178, 50, 44, "σ")
        node(540, 100, "+")
        node(540, 200, "⊙")
        box(575, 78, 60, 44, "z", "#009E73")
        box(655, 78, 95, 44, "解码器")
        box(630, 172, 125, 58, "", "#0072B2")
        text(692, 196, "重建项")
        text(692, 219, "−log p(x|z)", 14, "#555")
        box(630, 330, 125, 44, "−ELBO", "#555")
        box(215, 330, 190, 44, "KL 闭式", "#E69F00")
        svg.append(
            '<rect x="470" y="250" width="140" height="42" rx="7" fill="#fff" stroke="#777" stroke-width="2" stroke-dasharray="5 4"/>'
        )
        text(540, 277, "ε ~ N(0, I)", 17, "#555")
        text(540, 312, "与参数无关，无梯度", 14, "#555")
        # 前向
        arrow(70, 200, 95, 200)
        arrow(190, 170, 215, 100)
        arrow(190, 215, 215, 200)
        arrow(295, 94, 526, 94)
        arrow(295, 194, 335, 194)
        arrow(420, 194, 440, 194)
        arrow(490, 194, 526, 194)
        arrow(540, 250, 540, 214)
        arrow(540, 186, 540, 114)
        arrow(554, 94, 575, 94)
        arrow(635, 94, 655, 94)
        arrow(690, 122, 690, 172)
        arrow(690, 230, 690, 330)
        arrow(292, 122, 330, 330)
        arrow(240, 222, 240, 330)
        arrow(405, 345, 630, 345)
        # 反向：经 z 的一路与经 KL 的一路
        grad(725, 330, 725, 230)
        grad(725, 172, 725, 122)
        grad(655, 110, 637, 110)
        grad(575, 110, 555, 108)
        grad(526, 110, 297, 110)
        grad(549, 112, 549, 187)
        grad(526, 208, 492, 208)
        grad(440, 208, 422, 208)
        grad(335, 208, 297, 208)
        grad(630, 362, 407, 362)
        grad(352, 330, 306, 124)
        grad(265, 330, 265, 224)
        text(380, 408, "Normal.rsample() 走这条路径；Normal.sample() 在 no_grad 下采样，梯度在此中断", 16)
    elif n == 50:
        text(380, 76, "同一任务给出两行带标签记录，再询问第三行")
        for col, label in enumerate(("行", "字段 A", "字段 B", "标签")):
            text(125 + 170 * col, 124, label)
        for row, cells in enumerate((
            ("上下文 1", "2", "7", "0"),
            ("上下文 2", "8", "1", "1"),
            ("查询", "6", "4", "待预测"),
        )):
            color = "#009E73" if row == 2 else "#0072B2"
            for col, cell in enumerate(cells):
                box(55 + col * 170, 145 + row * 58, 140, 48, cell, color)
        text(380, 362, "一行内组合字段，跨行读取带标签的例子")
        text(380, 400, "查询行给出特征，模型输出各类概率", 17)
    elif n == 51:
        days = ("昨天", "今天", "明天")
        values = ("观测 10", "观测 13", "预测 15")
        for i, (day, value) in enumerate(zip(days, values)):
            x = 50 + 250 * i
            text(x + 80, 126, day)
            box(x, 147, 160, 64, value, "#009E73" if i == 2 else "#0072B2")
            if i < 2:
                arrow(x + 164, 179, x + 246, 179)
        text(255, 160, "+3", 17)
        text(505, 160, "+2", 17)
        text(380, 253, "预测起点", 17, "#0072B2")
        text(380, 312, "明日预测 = 今日实测 13 + 预计增量 2")
        text(380, 360, "在今天已排定的促销日历，可以作为预测输入", 17)
        text(380, 398, "等明天的实际销量揭晓，再计算这一步的误差", 17)
    elif n == 52:
        text(158, 91, "4 × 4 像素，数字标记区块")
        colors = ("#0072B2", "#009E73", "#B37A00", "#8250df")
        for row in range(4):
            for col in range(4):
                patch = (row // 2) * 2 + col // 2
                box(59 + 49 * col, 115 + 49 * row, 46, 46, str(patch + 1), colors[patch])
        arrow(267, 212, 350, 212)
        text(532, 149, "每个 2 × 2 区块投影为一个向量")
        for i, color in enumerate(colors):
            box(363 + 91 * i, 185, 79, 55, f"z{i + 1}", color)
        text(538, 278, "加上位置表示，送入 Transformer", 17)
        text(380, 360, "分类头汇总整图表征，密集预测头保留各位置的输出", 17)
    elif n == 53:
        for i, sentence in enumerate(("狗 咬 人 了", "人 咬 狗 了")):
            box(75 + i * 340, 80, 270, 60, sentence)
        text(380, 195, "两句词频相同、末字相同，只有前文顺序不同")
        box(25, 246, 225, 56, "词袋 / 嵌入平均", "#B37A00")
        box(268, 246, 225, 56, "只看末字的输出头", "#777")
        box(511, 246, 225, 56, "GRU 按顺序更新状态", "#009E73")
        text(137, 343, "两句表示相同", 17)
        text(380, 343, "末位输出相同", 17)
        text(623, 343, "末位状态不同", 17)
    elif n == 54:
        box(45, 83, 245, 64, "用户近期点击的物品")
        box(470, 83, 245, 64, "可推荐的物品库")
        arrow(171, 151, 284, 202)
        arrow(591, 151, 476, 202)
        box(205, 211, 350, 56, "召回一批候选", "#B37A00")
        arrow(380, 272, 380, 312)
        box(205, 319, 350, 56, "结合曝光场景逐候选打分", "#009E73")
        text(380, 412, "排序器在召回给出的候选中挑选最终展示的物品", 17)
    elif n == 55:
        text(380, 78, "图文检索怎样找出一对匹配的输入")
        box(65, 108, 250, 58, "一张雨伞的图片")
        box(445, 108, 250, 58, "一句有关雨伞的描述")
        arrow(190, 170, 190, 204)
        arrow(570, 170, 570, 204)
        box(65, 212, 250, 60, "图像编码器 → 向量 u", "#B37A00")
        box(445, 212, 250, 60, "文字编码器 → 向量 v", "#B37A00")
        arrow(203, 276, 309, 323)
        arrow(557, 276, 451, 323)
        box(190, 331, 380, 56, "比较归一化向量的内积", "#009E73")
        text(380, 415, "训练时让匹配描述在同批候选中得到更高分", 17)
    elif n == 57:
        columns = (("版本", 30, 182), ("如何读取历史", 222, 276), ("FFN 怎样选参数", 508, 222))
        for label, x, width in columns:
            text(x + width / 2, 95, label)
        rows = (
            ("Qwen3 稠密", "GQA 注意力", "共用一个 FFN"),
            ("Qwen3 MoE", "GQA 注意力", "路由选 top-k 专家"),
            ("Qwen3-Next", "完整注意力与状态更新分层", "共享专家与路由专家"),
        )
        for row, (cells, color) in enumerate(zip(rows, ("#0072B2", "#B37A00", "#009E73"))):
            for cell, (_, x, width) in zip(cells, columns):
                box(x, 118 + 73 * row, width, 57, cell, color)
        text(380, 359, "逐行读一个版本，逐列比较历史与参数的用法")
        text(380, 398, "Qwen3 的每头 Q/K 归一化作用于注意力打分之前", 17)
    elif n == 71:
        text(192, 82, "变分自编码器（VAE）", 20, "#0072B2")
        text(568, 82, "生成对抗网络（GAN）", 20, "#009E73")
        for col, (steps, color) in enumerate((
            (("编码 x 得到近似后验 q(z|x)", "从后验采样 z，再重建 x", "重建损失与后验到先验的 KL"), "#0072B2"),
            (("从先验取 z，生成样本 G(z)", "判别器读取真实和生成样本", "判别器与生成器各自更新"), "#009E73"),
        )):
            x = 24 + col * 376
            for i, label in enumerate(steps):
                box(x, 106 + i * 77, 336, 54, label, color)
                if i < 2:
                    arrow(x + 168, 163 + i * 77, x + 168, 178 + i * 77)
        text(380, 361, "在同一数据与采样预算下，比较生成质量和覆盖范围", 17)
    elif n == 59:
        for i, label in enumerate(["h(t−1)", "h(t)", "h(t+1)"]):
            box(45 + 245 * i, 185, 180, 70, label, "#B37A00")
            box(65 + 245 * i, 80, 140, 48, "输入 x", "#0072B2")
            arrow(135 + 245 * i, 130, 135 + 245 * i, 180)
            if i < 2:
                arrow(230 + 245 * i, 220, 285 + 245 * i, 220)
        text(380, 320, "固定系数：展开为同一因果卷积核", 18)
        text(380, 365, "选择性更新：当前内容改变衰减、写入或读取", 18)
    elif n == 60:
        box(30, 115, 155, 55, "key k", "#0072B2")
        box(30, 225, 155, 55, "value v", "#0072B2")
        box(270, 140, 220, 110, "S ← S + k vᵀ", "#B37A00")
        arrow(190, 142, 265, 175)
        arrow(190, 252, 265, 215)
        box(290, 55, 180, 48, "query q", "#0072B2")
        arrow(380, 105, 380, 135)
        box(555, 160, 175, 70, "qᵀ S / qᵀ z", "#009E73")
        arrow(495, 195, 550, 195)
        text(380, 330, "保存外积和，不保存每一条历史；z 保存归一化状态", 17)
        text(
            380, 375, "门控 / Delta 是其他写入规则，不能无条件沿用同一公式", 16
        )
    elif n == 61:
        points = [(100, 110), (205, 110), (165, 205), (90, 210)]
        rotated = [(570 - (y - 160), 160 + (x - 150)) for x, y in points]
        colors = ["#0072B2", "#009E73", "#B37A00", "#8250df"]
        for group in (points, rotated):
            for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]:
                svg.append(
                    f'<path d="M{group[a][0]} {group[a][1]}L{group[b][0]} {group[b][1]}" stroke="#aaa"/>'
                )
            for i, (x, y) in enumerate(group):
                svg.append(
                    f'<circle cx="{x}" cy="{y}" r="13" fill="{colors[i]}"/>'
                )
        arrow(285, 165, 440, 165)
        text(365, 135, "整体旋转 / 平移", 16)
        text(150, 275, "原子及距离图", 18)
        text(570, 275, "距离保持，能量保持", 18)
        text(380, 350, "力是向量：随坐标一起旋转；不代表随机模型物理准确", 16)
    elif n == 62:
        import math

        svg.append(
            '<path d="M65 195H710M65 80V310" stroke="#888" fill="none"/>'
        )
        for amplitude, color in [
            (70, "#0072B2"),
            (70 * math.exp(-0.2 * 9 * 0.4), "#B37A00"),
        ]:
            pts = " ".join(
                f"{70+630*i/128:.2f},{195-amplitude*math.sin(6*math.pi*i/128):.2f}"
                for i in range(129)
            )
            svg.append(
                f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>'
            )
        text(380, 335, "单一频率示意：热方程使幅值按 exp(−κk²t) 衰减", 17)
        text(380, 375, "网格可以改变；物理区间、单位与频率解释必须一致", 17)
    elif n == 63:
        box(40, 75, 220, 60, "观察状态与目标")
        box(490, 75, 220, 60, "产生未来动作块", "#B37A00")
        arrow(265, 105, 485, 105)
        for i in range(4):
            box(
                215 + i * 100,
                200,
                85,
                55,
                f"a{i+1}",
                "#009E73" if i == 0 else "#aaa",
            )
        arrow(600, 140, 600, 195)
        svg.append(
            '<path d="M250 260V335H150V140" fill="none" stroke="#777" stroke-width="2" marker-end="url(#a)"/>'
        )
        text(465, 315, "只执行前 K 步，再观测与重规划", 17)
        text(400, 385, "动作预测误差与闭环任务成功，分别检验", 18)
    elif n == 67:
        text(380, 75, "有效目标决定直接监督位置")
        for row, (label, values) in enumerate(
            [
                ("标签", ["1", "0", "0", "1"]),
                ("有效 m", ["1", "1", "0", "0"]),
                ("目标梯度", ["非零", "非零", "0", "0"]),
            ]
        ):
            text(140, 135 + row * 78, label, 17)
            for col, value in enumerate(values):
                box(
                    220 + col * 100,
                    103 + row * 78,
                    85,
                    53,
                    value,
                    "#009E73" if col < 2 else "#aaa",
                )
        text(380, 370, "先求逐位置损失，再除以有效数 2")
        text(380, 405, "只说明输出目标；输入屏蔽需要另行处理", 17)
    elif n == 70:
        text(380, 75, "真实前缀中的当前位置 → 下一个 token")
        for col, value in enumerate(["A", "B", "C", "D"]):
            x = 160 + col * 125
            box(x, 110, 95, 55, value)
            box(
                x,
                240,
                95,
                55,
                ["B", "C", "D", "PAD"][col],
                "#aaa" if col == 3 else "#009E73",
            )
            arrow(x + 47, 175, x + 47, 230)
        text(100, 145, "输入", 17)
        text(100, 275, "目标", 17)
        text(380, 350, "目标 = ids[:, 1:]；此图采用外部移位")
        text(380, 395, "PAD → ignore_index；有效 token 才进入分母", 17)
    elif n == 72:
        text(380, 75, "直线路径：噪声误差 = (1−t) × 速度误差")
        arrow(130, 340, 650, 340)
        arrow(130, 350, 130, 110)
        points = " ".join(
            f"{150 + k * 4.5:.2f},{340 - (1 - k / 100) ** 2 * 200:.2f}"
            for k in range(101)
        )
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="#0072B2" stroke-width="3"/>'
        )
        text(95, 145, "1", 16)
        text(150, 370, "t=0", 16)
        text(600, 370, "t=1", 16)
        text(450, 150, "平方误差权重：(1−t)²", 18, "#0072B2")
        text(380, 410, "同一预测的参数化转换，不等于无权重的目标相同", 16)
    elif n == 73:
        text(380, 75, "PPO 单样本代理：min(rA, clip(r)A)，ε=0.2")
        for center, advantage in [(210, 1), (550, -1)]:
            arrow(center - 125, 300, center + 125, 300)
            text(center, 110, f"优势 A={advantage:+d}")
            points = []
            for k in range(101):
                ratio = 0.4 + k * 0.012
                gain = min(
                    ratio * advantage, max(0.8, min(1.2, ratio)) * advantage
                )
                y = 290 - 90 * gain if advantage > 0 else 140 - 90 * gain
                points.append(f"{center - 100 + k * 2:.2f},{y:.2f}")
            svg.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="#0072B2" stroke-width="3"/>'
            )
            text(center, 333, "ratio r：0.4 → 1.6", 16)
        text(380, 380, "正优势限制过度提高；负优势限制过度降低")
        text(380, 412, "训练最小化此代理的负值；不是硬 KL 约束", 17)
    elif n == 66:
        # 同一残差横轴下的真实曲线：MSE=e²、MAE=|e|、Huber(delta=1)。
        text(380, 70, "相同误差，惩罚与梯度不同")
        arrow(100, 340, 675, 340)
        arrow(380, 355, 380, 95)
        for e in (-2, -1, 0, 1, 2):
            text(380 + e * 125, 365, str(e), 14)
        text(690, 340, "e", 16)
        for fn, color in [
            (lambda e: e * e, "#0072B2"),
            (lambda e: abs(e), "#B37A00"),
            (lambda e: 0.5 * e * e if abs(e) <= 1 else abs(e) - 0.5, "#009E73"),
        ]:
            points = " ".join(
                f"{380 + (-2 + k / 50) * 125:.2f},{340 - fn(-2 + k / 50) * 50:.2f}"
                for k in range(201)
            )
            svg.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>'
            )
        text(190, 400, "蓝：e²", 17, "#0072B2")
        text(380, 400, "黄：|e|", 17, "#B37A00")
        text(585, 400, "绿：Huber，δ=1", 17, "#009E73")
    elif n == 69:
        text(380, 68, "N 对表示 → N × N 相似度")
        for row in range(4):
            text(150, 120 + row * 63, f"查询 {row + 1}", 16)
            for col in range(4):
                box(
                    210 + col * 97,
                    90 + row * 63,
                    88,
                    50,
                    "配对" if row == col else "候选",
                    "#009E73" if row == col else "#aaa",
                )
        text(635, 185, "每行 CE", 18, "#0072B2")
        text(400, 375, "转置后再按列方向做 CE", 18, "#0072B2")
        text(380, 408, "非对角候选可能是假负例；温度缩放整个矩阵", 16)
    elif n == 74:
        text(380, 75, "L₁=(θ−1)²，L₂=(θ+1)²")
        arrow(100, 210, 670, 210)
        for x, label in [(180, "−1"), (380, "0"), (580, "1")]:
            text(x, 240, label)
        arrow(380, 185, 190, 185, "#0072B2")
        arrow(380, 155, 570, 155, "#009E73")
        text(235, 125, "梯度 ∇L₁=−2", 18, "#0072B2")
        text(535, 100, "梯度 ∇L₂=+2", 18, "#009E73")
        text(380, 295, "θ=0：等权总梯度为 0，但两项损失各为 1")
        text(380, 340, "100 L₁ + L₂：同一点的总梯度变成 −198")
        text(380, 390, "箭头表示梯度；梯度下降沿相反方向更新", 17)
    elif n == 75:
        text(380, 73, "训练时，标签比输入左移一格", 19)
        text(128, 136, "输入 ID", 18)
        text(128, 252, "训练标签", 18)
        for col, (token, target) in enumerate(
            zip(["3", "5", "7", "9"], ["5", "7", "9", "—"])
        ):
            x = 198 + col * 117
            text(x + 39, 99, f"位置 {col}", 15)
            box(x, 106, 78, 51, token)
            arrow(x + 39, 163, x + 39, 212)
            box(x, 222, 78, 51, target, "#009E73" if col < 3 else "#aaa")
        text(380, 319, "生成时先保存前缀 K/V，再接收新增 ID", 18)
        box(87, 340, 261, 60, "已缓存：位置 0–3")
        box(412, 340, 261, 60, "本次继续：位置 4、5", "#009E73")
        arrow(355, 370, 403, 370)
    elif n == 76:
        text(380, 73, "同一组投影的两种计算次序", 19)
        box(234, 95, 292, 50, "共享内容 c + 旋转位置键")
        arrow(318, 151, 247, 188)
        arrow(442, 151, 513, 188)
        box(67, 198, 278, 52, "先展开逐头 K 和 V", "#B37A00")
        box(415, 198, 278, 52, "把内容键投影移到 q 一侧", "#B37A00")
        arrow(206, 255, 206, 281)
        arrow(554, 255, 554, 281)
        box(67, 291, 278, 52, "按注意力权重汇集 V", "#009E73")
        box(415, 291, 278, 52, "先汇集 c，再恢复 V 的维度", "#009E73")
        text(206, 371, "40960 个缓存元素", 18, "#0072B2")
        text(554, 371, "576 个缓存元素", 18, "#0072B2")
        text(380, 406, "原版 V3，单 token、单层；两路输出相同", 17)
    elif n == 77:
        text(380, 73, "字段点积：只保存严格下三角", 19)
        matrix = [[5, 3, 8], [3, 9, 0], [8, 0, 16]]
        for j, letter in enumerate(("x", "a", "b")):
            text(236 + j * 84, 108, letter)
            text(158, 143 + j * 57, letter)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                box(
                    198 + j * 84,
                    118 + i * 57,
                    76,
                    44,
                    str(value),
                    "#009E73" if j < i else "#aaa",
                )
        text(575, 152, "取 a·x，b·x，b·a", 17)
        text(575, 188, "[3, 8, 0]", 19, "#009E73")
        arrow(444, 224, 546, 224)
        text(575, 260, "再拼接原稠密向量 x", 17)
        box(204, 319, 352, 60, "送入顶部 MLP：[1, 2, 3, 8, 0]", "#0072B2")
        text(380, 410, "x=(1,2)，a=(3,0)，b=(0,4)", 16)
    elif n == 78:
        text(380, 71, "短序列：真实输入位置 ≠ 有下一项标签的位置", 19)
        text(124, 155, "输入", 18)
        text(124, 254, "训练目标", 18)
        for col, (item, target) in enumerate(
            zip(["6", "7", "PAD", "PAD"], ["7", "—", "—", "—"])
        ):
            x = 184 + col * 123
            text(x + 45, 112, f"位置 {col}", 15)
            box(x, 126, 90, 48, item, "#0072B2" if col < 2 else "#aaa")
            box(x, 222, 90, 48, target, "#009E73" if col == 0 else "#aaa")
        arrow(229, 181, 229, 213)
        arrow(352, 181, 352, 210)
        text(380, 307, "训练时只有位置 0 有标签", 18)
        box(
            142,
            330,
            476,
            58,
            "推断时取位置 1 的状态，对候选 [5, 8, 9] 打分",
            "#0072B2",
        )
    elif n == 79:
        text(380, 72, "第 1 天，用户 1 有一次展示机会", 19)
        box(246, 97, 268, 49, "旧策略只选中一件商品")
        arrow(337, 153, 219, 190)
        svg.append(
            '<path d="M423 153L541 190" stroke="#888" stroke-width="2" stroke-dasharray="5 5"/>'
        )
        box(78, 198, 270, 59, "热门商品（实际展示）", "#0072B2")
        box(412, 198, 270, 59, "小众商品（未展示）", "#999")
        text(213, 300, "观察到点击 1", 21, "#0072B2")
        text(547, 300, "这次会不会点？未知", 21)
        text(380, 376, "未展示商品没有本次点击标签", 20)
        text(380, 420, "估计新策略时，每条请求都有预测，匹配的曝光还可提供残差。", 15, "#666")
    elif n == 80:
        text(380, 75, "每格是一个站点在一天的一条记录", 19)
        splits = [
            ("随机按行", ("训测训测", "测训训测"), ("同一站点跨集合", "训练可能用到测试日之后")),
            ("按站点", ("训训训训", "测测测测"), ("测试站点未见过", "两集合的日期可以重合")),
            ("按时间", ("训训测测", "训训测测"), ("用过去测试未来", "同一站点可能跨集合")),
        ]
        for panel, (label, rows, notes) in enumerate(splits):
            x = 22 + panel * 245
            text(x + 113, 123, label, 20)
            for day in range(1, 5):
                text(x + 78 + (day - 1) * 39, 174, f"日 {day}", 14)
            for row, assignments in enumerate(rows):
                y = 184 + row * 54
                text(x + 32, y + 24, f"站 {row + 1}", 14)
                for col, assignment in enumerate(assignments):
                    box(
                        x + 61 + col * 39, y, 34, 38, assignment,
                        "#0072B2" if assignment == "训" else "#B37A00",
                    )
            for row, note in enumerate(notes):
                text(x + 113, 328 + row * 28, note, 16)
        box(204, 390, 148, 38, "训 · 训练", "#0072B2")
        box(408, 390, 148, 38, "测 · 测试", "#B37A00")
    elif n == 86:
        text(380, 76, "固定第 5–8 天测得的组内 Brier 误差，改变曝光权重", 19)
        old_risk, new_risk = 0.161328125, 0.27625
        text(211, 124, f"老客的 A 误差 {old_risk:.3f}", 18, "#0072B2")
        text(549, 124, f"新客的 A 误差 {new_risk:.3f}", 18, "#7555A5")
        text(348, 176, "曝光占比（老客在左，新客在右）", 16)
        text(646, 176, "总 Brier 误差", 16)
        for row, old_share in enumerate([50, 10]):
            y = 196 + row * 88
            text(70, y + 31, ["日志", "目标"][row], 17)
            x = 134
            for share, fill, stroke in [
                (old_share, "#E7F3FC", "#0072B2"),
                (100 - old_share, "#F1E9FA", "#8250DF"),
            ]:
                width = 4.2 * share
                svg.append(
                    f'<rect x="{x}" y="{y}" width="{width}" height="50" fill="{fill}" stroke="{stroke}"/>'
                )
                text(x + width / 2, y + 31, f"{share}%", 16)
                x += width
            error = (old_risk * old_share + new_risk * (100 - old_share)) / 100
            text(646, y + 19, f"A  {error:.3f}", 19)
            text(646, y + 45, "B  0.250", 19)
        text(380, 390, "总体误差 = Σ（人群曝光占比 × 组内误差）", 19)
        text(380, 425, "B 两组误差均为 0.250。误差越低越好，展示至三位小数。", 15, "#666")
    elif n == 81:
        text(380, 77, "相同的平均绝对误差，可以来自不同的错误分布", 19)
        for row, (model, values, color) in enumerate([
            ("A", [0, 0, 0, 8], "#0072B2"),
            ("B", [2, 2, 2, 2], "#009E73"),
        ]):
            y = 125 + row * 102
            text(81, y + 36, "方案 " + model, 17)
            for column, value in enumerate(values):
                box(141 + 97 * column, y, 78, 59, str(value), color if value else "#999")
            text(636, y + 36, "MAE = 2", 18)
        text(380, 349, "A 的 RMSE 为 4，B 的 RMSE 为 2", 22)
        text(380, 403, "如果超过 5 度就必须复查，先看大误差出现了几次。", 17)
    elif n == 82:
        text(380, 75, "一张卡对应一座站，保留两套方案面对同一站的误差", 18)
        stations = [("甲", 4, 5), ("乙", 4, 5), ("丙", 10, 8)]
        for col, (station, a_error, b_error) in enumerate(stations):
            x = 42 + 232 * col
            text(x + 106, 130, f"{station}站", 18)
            box(x, 145, 212, 58, f"{a_error} − {b_error} = {a_error - b_error:+d}")
        arrow(380, 231, 380, 281)
        box(91, 294, 578, 57, "一轮重抽：甲、丙、丙 → (−1 + 2 + 2) ÷ 3 = 1", "#009E73")
        text(380, 406, "全部 27 种有序抽法中，有 12 种的平均差为 0。", 17)
    elif n == 85:
        text(380, 76, "同样四条误差，谁算一票？", 21)
        for x, station, a_error, b_error in [
            (48, "甲站 · 3 条", "A：1、1、1", "B：2、2、2"),
            (415, "乙站 · 1 条", "A：6", "B：3"),
        ]:
            text(x + 148, 129, station, 18)
            box(x, 145, 296, 57, a_error)
            box(x, 212, 296, 57, b_error, "#009E73")
        text(380, 330, "按读数等权，A 和 B 都是 2.25", 20)
        text(380, 381, "按站点等权，A 是 3.5，B 是 2.5", 20)
        text(380, 428, "若每站 MAE 都须 ≤ 4 度，A 在乙站超标，B 两站均达标", 16)
    elif n == 83:
        text(380, 75, "同一题互换答案位置，把两次投票还原为答案身份", 19)
        text(232, 130, "第一轮｜左 A，右 B", 17)
        text(431, 130, "第二轮｜左 B，右 A", 17)
        text(643, 130, "按题归并", 17)
        for y, question, second, color, result in [
            (156, 1, "投右 → A", "#0072B2", "A 一致胜"),
            (245, 4, "投左 → B", "#B37A00", "不一致"),
        ]:
            text(77, y + 34, f"题 {question}", 18)
            box(150, y, 164, 54, "投左 → A", "#0072B2")
            box(349, y, 164, 54, second, color)
            arrow(521, y + 27, 559, y + 27)
            box(568, y, 150, 54, result, "#009E73" if question == 1 else "#999")
        text(380, 359, "第一题换了位置仍选 A；第四题两次都选左边", 18)
        text(380, 408, "两次都投左可能受位置影响，需用更多题估计这种偏好", 16, "#666")
    elif n == 84:
        box(222, 75, 316, 52, "16 人入组，随机等分")
        for x, label, returns in [(195, "旧策略", 7), (565, "新策略", 5)]:
            arrow(380, 134, x, 170)
            box(x - 117, 179, 234, 50, f"{label} · 分配 8 人")
            arrow(x - 88, 259, x + 88, 259)
            text(x - 77, 286, "入组", 16)
            text(x + 65, 286, "第 7 天", 16)
            text(x, 329, f"{returns}/8 回访 = {returns / 8:.1%}", 21)
        text(380, 378, "新组 − 旧组 = −25 个百分点", 21)
        text(380, 425, "两组都观测完整的第 7 天，分母包含每组全部 8 人", 16, "#666")
    elif n == 90:
        box(229, 65, 302, 51, "汇总差 1,000 元，先读交易明细")
        arrow(380, 121, 380, 155)
        box(237, 163, 286, 56, "重复行能解释全部差额吗？")
        arrow(297, 226, 195, 269)
        text(234, 245, "能", 17)
        arrow(462, 226, 558, 269)
        text(526, 245, "还不能", 17)
        box(55, 277, 280, 57, "带着交易编号结束", "#009E73")
        box(420, 277, 280, 57, "还有预算就读退款表", "#B37A00")
        arrow(560, 340, 560, 365)
        box(377, 367, 366, 46, "对上则提交证据，缺表则报告", "#999")
        text(380, 446, "四份月报的结论相同。固定查两表共 8 次，按观察停下共 5 次。", 16)
    elif n == 92:
        text(380, 78, "先处理四个提示位置，再逐步生成三个位置", 20)
        text(102, 128, "要选出的 token", 17)
        text(345, 128, "不带缓存", 17)
        text(614, 128, "带缓存", 17)
        for row, (full, cached, detail) in enumerate([
            ("输入 4 个位置", "输入 4 个位置", "预填充并保存 K、V"),
            ("输入 5 个位置", "只送第 5 个位置", "读取缓存中的前 4 个"),
            ("输入 6 个位置", "只送第 6 个位置", "读取缓存中的前 5 个"),
        ]):
            y = 145 + row * 79
            text(102, y + 26, f"第 {row + 1} 个", 18)
            box(227, y, 236, 40, full, "#999")
            box(501, y, 226, 40, cached)
            text(614, y + 60, detail, 15)
        text(380, 410, "新位置输入总数为 15 和 6，最后一次选出的 token 还未前向。", 17)
    elif n == 95:
        box(175, 75, 410, 54, "收集一个累积窗口，数出有效标签")
        arrow(290, 136, 178, 188)
        arrow(470, 136, 551, 188)
        box(48, 196, 262, 53, "0 个有效标签", "#B37A00")
        box(387, 196, 333, 53, "两个微批分别有 1、2 个有效标签")
        arrow(179, 254, 179, 309)
        arrow(554, 254, 554, 283)
        box(48, 316, 262, 52, "跳过本次优化器更新", "#B37A00")
        box(387, 291, 333, 52, "分别求损失和，都除以 3 再反向")
        arrow(554, 348, 554, 377)
        box(387, 384, 333, 52, "累积结束，执行一次 AdamW 更新", "#009E73")
    elif n == 97:
        box(252, 68, 256, 50, "相同的输入　[1, 2]")
        arrow(310, 125, 211, 160)
        arrow(450, 125, 549, 160)
        for x, hidden, partial in ((210, "[1, 2]", "[1, 2]"), (550, "[4, 1]", "[6, 4]")):
            box(x - 132, 169, 264, 49, f"升维分片与 ReLU　{hidden}")
            arrow(x, 222, x, 252)
            box(x - 132, 261, 264, 49, f"降维分片部分和　{partial}", "#B37A00")
            arrow(x, 317, (x + 380) // 2, 356)
        box(233, 365, 294, 53, "All-reduce 求和　[7, 6]", "#009E73")
    elif n == 98:
        colors = ("#0072B2", "#009E73", "#B37A00")
        for x, label, color in zip((190, 335, 521), ("低精度权重", "梯度", "主权重与 Adam 状态"), colors):
            text(x, 93, label, 17, color)
        states = (
            ("普通数据并行", (2, 2, 12)),
            ("ZeRO-1", (2, 2, 3)),
            ("ZeRO-2", (2, 0.5, 3)),
            ("ZeRO-3", (0.5, 0.5, 3)),
        )
        for i, (name, sizes) in enumerate(states):
            y = 130 + i * 65
            text(112, y + 27, name, 18)
            x = 207
            for size, color in zip(sizes, colors):
                width = size * 29
                svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="38" fill="{color}" stroke="#fff"/>')
                x += width
            text(x + 24, y + 26, f"{sum(sizes):g}", 17)
        text(380, 410, "4 个数据并行 rank · 每卡每个原模型参数的常驻字节数", 17)
    elif n == 99:
        text(380, 84, "两个请求共享前 5 个 token，块大小为 4", 20)
        text(93, 161, "请求 A", 18)
        box(149, 127, 239, 53, "1　2　3　4", "#009E73")
        box(411, 127, 239, 53, "5　6　7　8")
        text(93, 258, "请求 B", 18)
        box(149, 224, 239, 53, "1　2　3　4", "#009E73")
        box(411, 224, 239, 53, "5　9　·　·", "#B37A00")
        arrow(268, 184, 268, 219)
        text(268, 316, "第一个完整块命中", 18, "#007A59")
        text(531, 316, "第二个块未命中", 18)
        text(380, 367, "请求 B 匹配 4 个位置，本次跳过 4 个", 19)
        text(380, 412, "重发 A 匹配 8 个位置，计算末位 logits 时须重算末块，只跳过 4 个", 16)
    elif n == 100:
        text(380, 83, "同一对请求按最长公共前缀分岔", 20)
        box(200, 118, 360, 55, "共同前缀　1　2　3　4　5", "#009E73")
        arrow(302, 181, 213, 239)
        arrow(458, 181, 547, 239)
        box(96, 249, 226, 53, "请求 A　6　7　8")
        box(438, 249, 226, 53, "请求 B　9")
        text(380, 365, "页大小为 1 时可复用 5 个 token", 19)
        text(380, 405, "页大小为 4 时向下对齐，可复用 4 个", 18)
    elif n == 102:
        box(205, 68, 350, 53, "AutoSaddler 提出运行程序改动")
        arrow(380, 126, 380, 168)
        box(207, 177, 346, 52, "候选 Agent 选择工具与下一步")
        arrow(380, 233, 380, 268)
        box(128, 274, 504, 58, "Meta-ARE 更新应用状态，记录 GAIA2 任务轨迹", "#009E73")
        text(380, 373, "状态与验证器提供反馈，轨迹返回提案与筛选环节", 18)
        text(380, 419, "Meta-Harness 在自己的任务与搜索协议下比较其他运行程序", 16)
    elif n == 103:
        text(380, 81, "固定题目与验证器，更新模型选择加法的概率", 20)
        for i, (label, prob, sample) in enumerate([
            ("初始", "0.500", "采样 6 条，通过 3 条"),
            ("更新一轮", "0.622", "再采 6 条，通过 4 条"),
            ("更新两轮", "0.706", "留给下一轮采样"),
        ]):
            x = 35 + i * 246
            box(x, 145, 202, 58, label)
            text(x + 101, 257, prob, 31, "#007A59")
            text(x + 101, 316, sample, 15)
            if i < 2:
                arrow(x + 207, 174, x + 237, 174)
        text(380, 399, "概率由参数决定，每轮通过条数还受抽样影响", 18)
    elif n == 104:
        text(380, 80, "给定一轮端到端耗时，只有其中 20 秒来自目标内核", 19)
        for y, label, duration in [(136, "原版", 20), (217, "新版", 10)]:
            text(80, y + 29, label)
            box(137, y, 376, 49, "其余工作 80 秒", "#999")
            box(513, y, duration * 5, 49, str(duration), "#009E73")
            text(673, y + 32, f"{80 + duration} 秒", 18)
        text(380, 329, "每次节约 10 设备秒，搜索与验收花去 180 设备秒", 19)
        text(380, 386, "第 18 次持平，第 19 次才有 10 设备秒可以投回研发", 17)
    elif n == 105:
        text(380, 82, "同样四项留出任务，改变每项最多允许几次尝试", 20)
        for x, name in [(124, "每项预算"), (345, "原版成功数"), (581, "偶数优先成功数")]:
            text(x, 137, name)
        for row, (budget, base, new) in enumerate([(1, 0, 1), (3, 2, 2), (8, 4, 4)]):
            y = 162 + row * 65
            text(124, y + 31, f"{budget} 次")
            box(273, y, 144, 46, f"{base}/4")
            box(509, y, 144, 46, f"{new}/4", "#009E73")
        text(380, 398, "预算为 3 时各有一道对方未解出的题，调用数分别为 11 和 10", 17)
    else:
        for i, label in enumerate(flow[:4]):
            box(
                65,
                65 + i * 85,
                630,
                58,
                label,
                ["#0072B2", "#B37A00", "#B37A00", "#009E73"][i],
            )
            if i < 3:
                arrow(380, 125 + i * 85, 380, 146 + i * 85)
    if n not in range(79, 87) and n not in (90, 92, 95, 97, 98, 99, 100, 102, 103, 104, 105):
        text(380, 438, "机制示意；数值与形状请结合本节代码检查", 14, "#666")
    svg.append("</g></svg>")
    path = ROOT / "figures" / f"lesson-ch{n}.svg"
    path.write_text("\n".join(svg))
    return path


def render():
    manifest = json.loads(MANIFEST.read_text())
    total = 0
    for key, entry in manifest.items():
        n = int(key)
        p = ROOT / "chapters" / f"ch{n}.html"
        s = p.read_text()
        # 生成区每次先清除，因此重复执行不会叠加片段。
        s = re.sub(
            r"<!-- lesson-generated:start -->.*?<!-- lesson-generated:end -->",
            "",
            s,
            flags=re.S,
        )
        s = re.sub(
            r'<details class="code-example"[^>]*>.*?</details>',
            "",
            s,
            flags=re.S,
        )
        s = re.sub(
            r'<section class="complete-code".*?</section>', "", s, flags=re.S
        )
        title = re.search(r"<h1>(.*?)</h1>", s)[1]
        flow = entry.get(
            "flow",
            [
                "明确输入的对象与张量轴",
                "按图追踪中间状态",
                "把当前概念实现为可检查的代码",
                "核对输出、梯度与失效条件",
            ],
        )
        diagram(n, title, flow)
        lead = (
            '<!-- lesson-generated:start --><p class="snippet-reading-note">下面的短片段摘自章末完整程序，承接该程序的变量和初始化；独立运行请使用章末源码。每段只关注当前概念。</p><figure class="lesson-diagram"><img src="../figures/lesson-ch'
            + key
            + '.svg" alt="'
            + escape(title, quote=True)
            + '的计算示意"><figcaption>'
            + escape("；".join(flow))
            + "</figcaption></figure><!-- lesson-generated:end -->"
        )
        pos = s.index("</p>", s.index('class="lead"')) + 4
        s = s[:pos] + lead + s[pos:]
        grouped = {}
        for i, spec in enumerate(entry["snippets"], 1):
            code = extract(spec)
            total += 1
            figure = (
                '<!-- lesson-generated:start --><figure class="code-snippet" data-source="'
                + escape(spec["source"], quote=True)
                + '" data-snippet="'
                + str(i)
                + '"><figcaption>片段 '
                + str(i)
                + " · "
                + escape(spec["caption"])
                + "</figcaption><p>"
                + escape(spec["explanation"])
                + '</p><pre><code class="language-python">'
                + escape(code)
                + '</code></pre><p class="snippet-source">摘自 '
                + escape(source_label(spec["source"]))
                + " · "
                + escape(spec["node"])
                + '；<a href="#complete-code">完整代码见章末</a></p></figure><!-- lesson-generated:end -->'
            )
            grouped.setdefault(spec["section"], []).append(figure)
        headings = list(re.finditer(r"<h2(?: [^>]*)?>\d+\.\d+\.(\d+)\s", s))
        inserts = []
        for section, figures in grouped.items():
            heading = next((h for h in headings if int(h[1]) == section), None)
            if not heading:
                raise ValueError(f"chapter {key}: missing section {section}")
            following = re.search(
                r'<h2|<section class="references"', s[heading.end() :]
            )
            pos = (
                heading.end() + following.start()
                if following
                else s.index("</main>")
            )
            inserts.append((pos, "\n".join(figures)))
        for pos, text in sorted(inserts, reverse=True):
            s = s[:pos] + text + s[pos:]
        full = '<section class="complete-code" id="complete-code"><h2>章末完整代码：中文注释版</h2><p>下面是与上述片段同源的完整程序。代码保留所有初始化、验证和运行入口；各独立实验分别给出文件。</p>'
        if entry.get("dependencies"):
            links = []
            for dependency in entry["dependencies"]:
                path = source_path(dependency).relative_to(ROOT)
                links.append(f'<a href="../{path.as_posix()}">{escape(path.name)}</a>')
            full += "<p>单独下载本章程序时，请把 " + " 和 ".join(links) + " 放在程序所在目录。</p>"
        for source in entry["sources"]:
            text = source_path(source).read_text()
            relative = source_path(source).relative_to(ROOT).as_posix()
            command = entry.get("commands", {}).get(source, "python " + relative)
            full += (
                '<p><a href="../'
                + relative
                + '">下载 '
                + source_label(source)
                + '</a></p><pre><code class="language-bash">'
                + escape(command)
                + '</code></pre><details class="code-example" open><summary>'
                + escape(source_label(source))
                + ' · 完整代码</summary><pre><code class="language-python">'
                + escape(text)
                + "</code></pre></details>"
            )
        full += "</section>"
        pos = s.index('<section class="references">')
        s = s[:pos] + full + s[pos:]
        # 只规范 HTML 片段间的空行；绝不改动 pre 内的源码空白。
        chunks = re.split(r"(<pre>.*?</pre>)", s, flags=re.S)
        s = "".join(
            chunk if i % 2 else re.sub(r"\n{2,}", "\n", chunk)
            for i, chunk in enumerate(chunks)
        )
        p.write_text(s)
    print(
        f"Rendered {total} source-derived snippets and {len(manifest)} illustrated chapters"
    )


if __name__ == "__main__":
    from render_toc import render as render_toc

    render()
    render_toc()

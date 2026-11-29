"""从首页的编号章标题生成可独立分享的词云 PNG。"""

from collections import Counter
from functools import lru_cache
from html import unescape
from pathlib import Path
import math
import random
import re

import jieba
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
FONTS = Path("/usr/share/fonts/opentype/noto")
WIDTH, HEIGHT = 1600, 1000
LEFT, TOP, RIGHT, BOTTOM = 58, 139, 1542, 910
GRID = 4
EXPORT_SCALE = 2
PALETTE = ("#244658", "#216B70", "#75516D", "#386387", "#55683D", "#A34E36")
TITLE_RE = re.compile(r'<h3><a href="chapters/[^"#]+"><span class="toc-number">([0-9.]+)</span> <span>([^<]+)</span></a></h3>')
ENGLISH = re.compile(r'Flow Matching|Diffusion Transformer|Loop Transformer|Vision Transformer|Linear Attention|DeepSpeed ZeRO|KV 缓存|[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*')

# 保护标题中出现的复合术语，单次出现的中文词只在可辨识的主题词中取用。
TERMS = set("""
人工智能 线性代数 神经元 向量 张量 广播 自动求导 梯度累积 正则化 梯度冲突 分段非线性
卷积 卷积网络 感受野 局部窗口 参数共享 残差 序列训练 条件生成 潜变量 模式塌缩 注意力
交叉注意力 多尺度 跳连 反向采样 速度场 选择性状态 动态系统 多模态 读出头 生成式读出
纵向混合 横向混合 逻辑回归 特征交叉 序列建模 生成式推荐 推荐系统 长上下文 条件计算
表格学习 线性模型 时间序列 基础模型 自然语言 大模型 大语言模型 架构解剖 具身智能
强化学习 循环网络 特征融合 分子图 神经算子 专家路由 点积交互 神经网络 双塔 图像
预训练 交叉熵 结构化输出 分位数 不确定性 掩码 正负样本 码长 排序目标 对比目标
复合目标 学习目标 反馈信号 更新机制 过拟合 偏好 权重 策略 梯度 预填充 延迟
吞吐 时延 调度 前缀复用 工具调用 任务分派 行动闭环 推理服务 推理策略
基础设施 解码 评测 训练 推理 采样 扩散 生成 优化 反馈 改进 搜索 训练信号
动作生成 计算路径 迁移 参数 记忆 结构 测试 基准 非线性 知识 目标 单元 诊断 概率
朴素预测 分类目标 回归目标 序列目标 朴素目标 统一读入 统一读出 推荐评测 结构化生成
""".split())
STOP = set("""
一个 一种 一次 一轮 一层 多层 多个 两个 两种 哪些 哪里 什么 为何 为什么 怎样 如何 怎么
之间 之后 一点 这类 真正 有效 这样 这个 没有 哪里 下一轮 下一代 下一步 下一个
逐步 走到 回到 变成 同一张 不同 里面 得到 产生 什么样 需要 能力 改善 一场 所有
细节 开始 里面 不能 下一 基本 单个 方向 发生 自己 选择 为什么 什么 完成 我们
""".split())


def count_terms(index):
    counts = Counter()
    chapters = TITLE_RE.findall(index)
    if not chapters:
        raise ValueError("未找到首页的编号章标题")
    segmenter = jieba.Tokenizer()
    for term in sorted(TERMS):
        segmenter.add_word(term, freq=1000000)
    for _, encoded in chapters:
        title = unescape(encoded)
        words = set()
        for match in ENGLISH.finditer(title):
            term = match.group()
            words.add("注意力" if term == "attention" else term)
        for fragment in ENGLISH.split(title):
            words.update(w for w in segmenter.cut(fragment, HMM=False)
                         if len(w) >= 2 and re.fullmatch(r'[\u3400-\u9fff]+', w) and w not in STOP)
        counts.update(sorted(words))
    topics = {w: n for w, n in counts.items() if n > 1 or w in TERMS or re.search('[A-Za-z]', w)}
    return topics, len(chapters), len({number.split('.')[0] for number, _ in chapters})


@lru_cache(maxsize=256)
def font(size, family="Sans", weight="Bold"):
    # Noto CJK 字体集合的第三个字体是简体中文。
    return ImageFont.truetype(str(FONTS / f"Noto{family}CJK-{weight}.ttc"), size, index=2)


def place(words, scale):
    # 以网格上的积分图查找整块文字可用的位置，所有相同词频使用同样的字号。
    cols, rows = (RIGHT - LEFT) // GRID, (BOTTOM - TOP) // GRID
    yy, xx = np.ogrid[:rows, :cols]
    occupied = (abs((xx + 0.5) / cols * 2 - 1)**2.8
                + abs((yy + 0.5) / rows * 2 - 1)**2.8 > 1)
    rng = random.Random(112)
    layout = []
    for index, (word, count) in enumerate(words):
        size = round(scale * (1 + 0.78 * math.log2(count)))
        face = font(size)
        bounds = face.getbbox(word)
        w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
        gw, gh = math.ceil((w + 11) / GRID), math.ceil((h + 8) / GRID)
        if gw > cols or gh > rows:
            return None
        prefix = np.pad(occupied, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        totals = prefix[gh:, gw:] - prefix[:-gh, gw:] - prefix[gh:, :-gw] + prefix[:-gh, :-gw]
        y, x = np.nonzero(totals == 0)
        if len(x) == 0:
            return None
        spread = min(0.29, 0.035 + index * 0.006)
        tx = cols * (0.5 + rng.uniform(-spread, spread))
        ty = rows * (0.5 + rng.uniform(-spread, spread))
        best = np.argmin(((x + gw/2 - tx) / cols)**2 + ((y + gh/2 - ty) / rows)**2)
        col, row = int(x[best]), int(y[best])
        occupied[row:row+gh, col:col+gw] = True
        layout.append((word, count, size, LEFT + GRID * (col + gw/2), TOP + GRID * (row + gh/2)))
    return layout


def render():
    counts, chapters, parts = count_terms((ROOT / "index.html").read_text())
    words = sorted(counts.items())
    random.Random(23).shuffle(words)
    words.sort(key=lambda entry: -entry[1])
    for scale in range(48, 9, -1):
        layout = place(words, scale)
        if layout:
            break
    else:
        raise ValueError("词语无法放入画布")
    s = EXPORT_SCALE
    canvas = Image.new("RGB", (WIDTH*s, HEIGHT*s), "#FFFCF7")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size, color, anchor="ls", family="Sans", weight="Regular"):
        draw.text((x*s, y*s), text, font=font(size*s, family, weight), fill=color, anchor=anchor)

    ink, muted = "#193D46", "#576A68"
    label(60, 93, "章节标题词云", 43, ink, family="Serif", weight="Bold")
    label(1540, 88, "Thinking in Artificial Intelligence", 25, ink, "rs", "Serif")
    draw.line((60*s, 113*s, 1540*s, 113*s), fill="#BBC9C2", width=s)
    for i, (word, count, size, cx, cy) in enumerate(layout):
        face = font(size*s)
        x0, y0, x1, y1 = face.getbbox(word)
        color = ink if i == 0 else PALETTE[i % len(PALETTE)]
        draw.text((cx*s-(x0+x1)/2, cy*s-(y0+y1)/2), word, font=face, fill=color)
    draw.line((60*s, 935*s, 1540*s, 935*s), fill="#BBC9C2", width=s)
    label(60, 974, f"全书 {parts} 篇  ·  {chapters} 个章标题", 20, ink)
    label(1540, 974, "术语按整体统计，字号越大，涉及的章节越多。", 18, muted, "rs")
    target = ROOT / "figures" / "chapter-title-wordcloud.png"
    canvas.save(target, dpi=(300,300), optimize=True)
    print(f"{target.name}: {chapters} 章，{len(words)} 个词；" + str(words[:12]))


if __name__ == "__main__":
    render()

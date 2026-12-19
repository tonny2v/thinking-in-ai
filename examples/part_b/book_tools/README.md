# 图示、代码片段、完整源码与目录

`snippets.json` 维护每个稳定页面文件对应的源文件、AST 节点、语句范围和讲解位置。

在仓库根目录执行：

```bash
python examples/part_b/book_tools/render.py
```

生成器从真实 `.py` 文件中抽取完整语句，保留相邻中文注释并去除外围缩进；正文短片段和章末完整代码因此只有一份源头。短片段承接完整程序的初始化，不默认可脱离上下文独立运行。完整程序提供下载链接。

同时生成 `figures/lesson-ch*.svg`，包含输入、状态、路径或数值矩阵。它们是机制示意，不是预训练能力证据。渲染器可重复执行，不应修改可运行代码或 `pre` 内的源码空白。

首页目录从正文的编号章名和节名生成，原有节锚点会继续使用。若只需更新目录，可运行 `python examples/part_b/book_tools/render_toc.py`。

新增章时，在首页相应篇的列表里加入 `<li class="toc-chapter" data-chapter="文件名.html"></li>`，再运行生成器。章序由首页的列表和前后页导航共同确定。运行 `python examples/part_b/book_tools/check_book.py` 检查正文、目录和导航是否一致。

## 情境插图与逻辑图层

场景和实物用 WebP 或 PNG，放在 `figures/`。在对应段落旁、自动生成区块外用 `<figure class="illustration">` 排版。先看读者需要从画面中判断什么，再决定是否添加 SVG。

- 直接观察就能看出差别时，用带原始宽高、`loading="lazy"` 和 `alt` 的 `<img>`。并排对照可参考 4.6.4 的 `.illustration-pair`。
- 要沿原图比较方向或路径时，参考 2.20.5。把图片和内联 SVG 放在同一个 `.scene` 中，让 `viewBox` 与图片宽高比一致。用线型和颜色共同区分路径，在 `.figure-key` 里列出图例。
- 需要放大局部、对齐刻度或复用画面中的物件时，参考 3.16.1、12.4.3 和 13.3.1。在内联 SVG 中用 `<image href="../figures/…">` 引用原图，用 `<use>` 复用。整幅图设置 `role="img"` 和描述关键差异的 `aria-label`。
- 需要对照过程和结果时，可参考 2.19.1 的加噪过程、4.3.7 的分割掩码和 8.3.3 的分组评测。用 A、B、C 标出分图，统一裁剪区域和坐标尺度。图注说明哪些是教学示意、哪些是公式计算、哪些是论文实测。

网页和 PDF 共用静态插图。所有对照条件应同时可见，避免用单选框、复选框、按钮或脚本切换图层。发布前在窄屏、关闭脚本和 A4 打印预览下检查标注、图例、分页和图注。

图 2.19-2 的 PNG 和系数曲线随书提供。只有重新计算这幅图时才需要 Node.js 和 `sharp`，在仓库根目录运行 `node examples/part_b/book_tools/render_diffusion.cjs`。脚本用固定种子生成一份标准高斯噪声，复用 `diffusion.py` 的 100 步日程，输出三个时刻的系数供核对。修改日程后也要同步更新正文和图中标注。

## 章节标题词云

在仓库根目录运行 `python examples/part_b/book_tools/render_wordcloud.py` 可更新首页链接的 PNG。脚本从目录读取编号章名，用 jieba 分词并保留复合术语，同一词在同一章计一次。渲染需 Pillow、NumPy、jieba 0.42.1 和 Noto CJK 字体。

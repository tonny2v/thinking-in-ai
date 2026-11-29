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

## 章节标题词云

在仓库根目录运行 `python examples/part_b/book_tools/render_wordcloud.py` 可更新首页链接的 PNG。脚本从目录读取编号章名，用 jieba 分词并保留复合术语，同一词在同一章计一次。渲染需 Pillow、NumPy、jieba 0.42.1 和 Noto CJK 字体。

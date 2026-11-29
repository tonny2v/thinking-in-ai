"""按正文章名和节名生成首页的三级目录。"""

from html import escape, unescape
from pathlib import Path
import re
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[3]
HEADING = re.compile(r"<(h[12])\b([^>]*)>(.*?)</\1>", re.S)
HEADING_ID = re.compile(r"""\s+id=(["'])([^"']+)\1""")
CHAPTER_ROW = re.compile(
    r'<li class="toc-chapter" data-chapter="([a-z\d-]+\.html)"( data-sections-open)?>'
    r'(?:\s*<h3>.*?</h3>\s*<details(?: open)?>.*?</details>)?\s*</li>',
    re.S,
)


def numbered_heading(markup):
    text = " ".join(unescape(re.sub(r"<[^>]+>", "", markup)).split())
    return re.fullmatch(r"(\d+\.\d+(?:\.\d+)?) (.+)", text)


def chapter_row(path, source, *, open_sections=False):
    """补齐节标题锚点，并返回更新后的正文和目录行。"""
    chapters = []
    sections = []
    existing_ids = {unescape(match[2]) for match in HEADING_ID.finditer(source)}

    def collect(match):
        tag, attrs, title = match.groups()
        numbered = numbered_heading(title)
        if not numbered:
            return match[0]
        number, label = numbered.groups()
        if tag == "h1":
            chapters.append((number, label))
        elif number.count(".") == 2:
            anchor = HEADING_ID.search(attrs)
            if anchor:
                target = unescape(anchor[2])
            else:
                target = f'section-{number.replace(".", "-")}'
                if target in existing_ids:
                    raise ValueError(f"{path.name} 已有锚点 {target}")
                existing_ids.add(target)
                attrs += f' id="{target}"'
            sections.append((number, label, target))
        return f"<{tag}{attrs}>{title}</{tag}>"

    updated = HEADING.sub(collect, source)
    if len(chapters) != 1 or not sections:
        raise ValueError(f"{path.name} 需要一个编号章名和至少一个编号小节")
    number, title = chapters[0]
    target = f"chapters/{path.name}"
    open_flag = " data-sections-open" if open_sections else ""
    row = [
        f'<li class="toc-chapter" data-chapter="{path.name}"{open_flag}>',
        f'  <h3>{numbered_link(target, number, title)}</h3>',
        '  <details open>' if open_sections else '  <details>',
        f'    <summary aria-label="{number} 章小节">小节</summary>',
        '    <ol class="toc toc-sections">',
    ]
    for section, label, anchor in sections:
        href = f"{target}#{quote(anchor)}"
        row.append(f"      <li>{numbered_link(href, section, label)}</li>")
    row.extend(["    </ol>", "  </details>", "</li>"])
    return updated, "\n".join(row)


def numbered_link(target, number, title):
    return (
        f'<a href="{escape(target, quote=True)}"><span class="toc-number">'
        f'{number}</span> <span>{escape(title)}</span></a>'
    )


def render():
    index = ROOT / "index.html"
    source_index = index.read_text()
    chapter_updates = {}

    def replace(match):
        path = ROOT / "chapters" / match[1]
        if path in chapter_updates:
            raise ValueError(f"{path.name} 在主目录出现多次")
        source = path.read_text()
        updated, row = chapter_row(path, source, open_sections=bool(match[2]))
        chapter_updates[path] = (source, updated)
        return row

    updated, count = CHAPTER_ROW.subn(replace, source_index)
    if not count:
        raise ValueError("首页没有编号章节的目录行")
    for path, (source, chapter) in chapter_updates.items():
        if chapter != source:
            path.write_text(chapter)
    if updated != source_index:
        index.write_text(updated)
    print(f"Rendered three-level TOC for {count} chapters")


if __name__ == "__main__":
    render()

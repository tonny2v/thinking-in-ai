"""验证全书目录、双向导航、片段同源、完整代码和本地资源。"""

from pathlib import Path
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import importlib.util
import json
import re
from xml.etree import ElementTree

from render_toc import CHAPTER_ROW, chapter_row

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "book_render", Path(__file__).with_name("render.py")
)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.stack = []
        self.code = []
        self.capture = None
        self.text = ""
        self.nav = {}
        self.headings = []

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if "figure" in self.stack:
            assert tag not in {"input", "button", "select", "canvas"}, (
                "图中应直接展示各个状态，以便导出 PDF", self.getpos(), tag
            )
        if "id" in data:
            assert data["id"] not in self.ids, data["id"]
            self.ids.add(data["id"])
        for key, value in attrs:
            if key in ("src", "href") and value:
                self.links.append(value)
            if key == "srcset" and value and "data:" not in value:
                # 窄屏和打印可能使用不同的机制图，逐一检查本地候选文件。
                self.links.extend(item.split()[0] for item in value.split(",") if item.strip())
        if tag not in {
            "meta",
            "link",
            "img",
            "br",
            "hr",
            "input",
            "source",
            "wbr",
            "area",
            "base",
            "col",
            "embed",
            "param",
            "track",
        }:
            self.stack.append(tag)
        if tag == "code" and data.get("class", "").startswith("language-"):
            self.capture = data["class"].removeprefix("language-")
            self.text = ""
        if tag == "a" and data.get("class") in ("nav-prev", "nav-next"):
            self.nav[data["class"]] = data["href"]
        if tag in ("h1", "h2"):
            self.headings.append([tag, ""])

    def handle_endtag(self, tag):
        assert self.stack and self.stack.pop() == tag, ("invalid nesting", tag)
        if tag == "code" and self.capture:
            self.code.append(dict(language=self.capture, source=self.text))
            self.capture = None

    def handle_data(self, text):
        if self.capture:
            self.text += text
        if self.headings and self.headings[-1][0] in self.stack:
            self.headings[-1][1] += text


def check_numbering(pages, groups, part_ids):
    """章号按篇内阅读顺序排列，节号沿用章节自己的顺序。"""
    index = (ROOT / "index.html").read_text()
    guides = {"b-intro.html", "intro.html", "epilogue.html", "d-intro.html"}
    count = 0
    for part, (part_id, group) in enumerate(zip(part_ids, groups, strict=True), 1):
        assert (
            f'id="{part_id}" class="part-heading">第 {part} 篇' in index
        ), part
        chapters = [name for name in group if name not in guides]
        part_body = index.split(f'<section class="toc-part" aria-labelledby="{part_id}">', 1)[1]
        part_body = part_body.split("</section>", 1)[0]
        rows = list(CHAPTER_ROW.finditer(part_body))
        assert [row[1] for row in rows] == chapters, part_id
        for chapter, row in enumerate(rows, 1):
            name = row[1]
            path = ROOT / "chapters" / name
            prefix = f"{part}.{chapter}"
            headings = pages[path].headings
            assert headings[0][1].startswith(prefix + "　"), name
            sections = [
                heading.split(maxsplit=1)[0]
                for tag, heading in headings
                if tag == "h2" and re.match(r"^\d", heading)
            ]
            expected = [f"{prefix}.{n}" for n in range(1, len(sections) + 1)]
            assert sections and sections == expected, (name, sections)
            source = path.read_text()
            anchored, expected_row = chapter_row(path, source, open_sections=bool(row[2]))
            assert anchored == source and expected_row == row[0], name
            count += 1
    assert len(list(CHAPTER_ROW.finditer(index))) == count
    return count


def check_citations(groups):
    """核对 Part D–L 每条正文引用与章末编号的对应关系。"""
    count = 0
    for group in groups:
        for name in group:
            if name == "d-intro.html":
                continue
            text = (ROOT / "chapters" / name).read_text()
            body, refs = text.split('<section class="references">', 1)
            refs = refs.split("</section>", 1)[0]
            assert "<h2>参考文献</h2>" in refs, name
            entries = re.findall(
                r'<li id="(ref-\d+)"><span class="ref-year">([^<]+)</span>'
                r'.*?<cite>[^<]+</cite>.*?<span class="ref-ids">([^<]+)</span></li>',
                refs,
                re.S,
            )
            assert entries and len(entries) == refs.count("<li"), name
            years = [year for _, year, _ in entries]
            assert all(re.fullmatch(r"\d{4}|—", year) for year in years), name
            assert years == sorted(years), name
            expected = {
                (ref, label)
                for ref, _, labels in entries
                for label in labels.split("、")
            }
            citations = re.findall(
                r'<a class="cite" href="#(ref-\d+)">\[([^\]]+)\]</a>', body
            )
            assert len(citations) == body.count('class="cite"'), name
            assert set(citations) == expected, (name, set(citations) ^ expected)
            count += len(entries)
    return count


def main():
    pages = {}
    urls = set()
    links = 0
    blocks = []
    for path in ROOT.rglob("*.html"):
        page = Page()
        page.feed(path.read_text())
        assert not page.stack, path
        pages[path.resolve()] = page
        blocks.extend(page.code)
    for path, page in pages.items():
        urls.add(str(path.relative_to(ROOT)))
        for value in page.links:
            link = urlsplit(value)
            if link.scheme or link.netloc:
                continue
            target = (
                (path.parent / unquote(link.path)).resolve()
                if link.path
                else path
            )
            assert target.is_relative_to(ROOT) and target.is_file(), (
                path,
                value,
            )
            if link.fragment and target in pages:
                assert unquote(link.fragment) in pages[target].ids, (
                    path,
                    value,
                )
            urls.add(str(target.relative_to(ROOT)))
            links += 1
    manifest = json.loads(Path(__file__).with_name("snippets.json").read_text())
    count = 0
    full = 0
    for key, entry in manifest.items():
        n = int(key)
        text = (ROOT / "chapters" / f"ch{n}.html").read_text()
        figures = re.findall(
            r'<figure class="code-snippet".*?</figure>', text, re.S
        )
        assert len(figures) == len(entry["snippets"]), key
        for figure in figures:
            snippet_number = int(re.search(r'data-snippet="(\d+)"', figure)[1])
            selection = entry["snippets"][snippet_number - 1]
            value = unescape(
                re.search(
                    r'<code class="language-python">(.*?)</code>', figure, re.S
                )[1]
            )
            assert value == renderer.extract(selection), (
                key,
                selection["caption"],
            )
            count += 1
        complete = re.search(
            r'<section class="complete-code".*?</section>', text, re.S
        )[0]
        codes = re.findall(
            r'<code class="language-python">(.*?)</code>', complete, re.S
        )
        assert [unescape(s) for s in codes] == [
            renderer.source_path(source).read_text()
            for source in entry["sources"]
        ], key
        full += len(codes)
        assert all(
            x in text
            for x in [
                "prism-core.min.js",
                "prism-python.min.js",
                "prism-bash.min.js",
            ]
        ), key
        if n <= 49 or n in (59, 60):
            assert "横向混合" not in text and "纵向混合" not in text, key
    for path in ROOT.glob("figures/*.svg"):
        ElementTree.parse(path)
    groups = (
        ["a-history.html", "a-symbolic.html", "a-statistical.html", "a-deep-learning.html",
         "a-reinforcement.html", "a-transformer.html", "a-scale.html", "a-generative.html"],
        ["b-intro.html"]
        + [f"ch{n}.html" for n in range(28, 49)]
        + ["ch49.html", "ch59.html", "ch60.html"],
        ["intro.html", "ch00.html"]
        + [f"ch{n:02}.html" for n in range(1, 10)]
        + [f"ch{n}.html" for n in range(10, 25)]
        + ["epilogue.html"],
        ["d-intro.html"]
        + [f"ch{n}.html" for n in range(50, 56)]
        + ["ch61.html", "ch62.html", "ch63.html"]
        + ["ch56.html", "ch57.html", "ch58.html"]
        + [f"ch{n}.html" for n in range(75, 79)],
        [
            "learning-feedback.html",
            "ch25.html",
            "ch26.html",
            "ch27.html",
            "learning-autoresearch.html",
            "learning-gepa.html",
            "learning-nested.html",
            "learning-validation.html",
        ],
        [f"ch{n}.html" for n in (116, 117, 118, 119, 120, 125, 121, 122, 123, 124)],
        [f"ch{n}.html" for n in range(64, 75)],
        [f"ch{n}.html" for n in (85, 80, 81, 82, 79, 86, 83, 84)],
        [f"ch{n}.html" for n in (95, 127, 128, 129, 130, 112, 113, 114, 96, 98, 97, 115)],
        [f"ch{n}.html" for n in (91, 92, 93, 94, 99, 100, 126)],
        [f"ch{n}.html" for n in range(87, 91)],
        [f"ch{n}.html" for n in range(101, 106)],
        [f"ch{n}.html" for n in range(106, 112)],
    )
    part_ids = [f"part-{letter}" for letter in "abcde"] + ["part-data", "part-f", "part-g"] + ["part-training", "part-inference", "part-h", "part-rsi", "part-outlook"]
    numbered = check_numbering(pages, groups, part_ids)
    cited = check_citations(groups[3:])
    chain = [name for group in groups for name in group]
    for a, b in zip(chain, chain[1:]):
        assert pages[ROOT / "chapters" / a].nav.get("nav-next") == b, (a, b)
        assert pages[ROOT / "chapters" / b].nav.get("nav-prev") == a, (a, b)
    assert set(part_ids) <= pages[ROOT / "index.html"].ids
    Path("/tmp/book-code-blocks.json").write_text(json.dumps(blocks))
    Path("/tmp/book-local-resources.json").write_text(json.dumps(sorted(urls)))
    summary = f"{len(pages)} HTML pages; {links} local links/anchors; {len(urls)} unique local resources; {count} source-derived snippets; {full} complete programs; {numbered} numbered chapters; {cited} linked bibliography entries in Part D–L."
    print("PASS:", summary)
    Path("/tmp/book-final-validation.txt").write_text(summary)


if __name__ == "__main__":
    main()

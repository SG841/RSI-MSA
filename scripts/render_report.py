"""Typeset the five-page loop report and earlier articles from Markdown."""

import argparse
import html
import re
from pathlib import Path
from urllib.parse import urlsplit

import pymupdf
from markdown_it import MarkdownIt
from weasyprint import HTML
from weasyprint.text.fonts import FontConfiguration

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def repository(url):
    """Print the full address beside a QR code for the paper copy."""
    import segno

    parts = urlsplit(url)
    if (
        parts.scheme not in ("https", "http")
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
        or not parts.path.strip("/")
    ):
        raise ValueError("Provide an HTTP(S) repository URL without credentials or parameters")
    qr = segno.make_qr(url, error="m").png_data_uri(scale=8, border=4)
    address = html.escape(url, quote=True)
    return (
        '<div class="repo-link">'
        f'<a href="{address}"><img src="{qr}" alt="代码仓库二维码"></a>'
        f'<div><strong>代码仓库</strong><br><a href="{address}">{address}</a></div></div>'
    )


def article(text, md, repo_url):
    """Keep the source readable on Git. Only allow inline subscript and superscript tags."""
    sections = []
    for page in text.split("\n---\n"):
        body = md.render(page.strip())
        body = re.sub(r"&lt;(/?su[bp])&gt;", r"<\1>", body)
        body = re.sub(r"<p><strong>表 ", '<p class="caption"><strong>表 ', body)
        body = re.sub(r"<p><strong>图 ", '<p class="legend"><strong>图 ', body)
        body = re.sub(
            r"<blockquote>\s*<p>(.+?)\s+(\(\d+\))</p>\s*</blockquote>",
            r'<div class="equation">\1<span>\2</span></div>',
            body,
        )
        link = re.search(r'<p><strong>代码仓库</strong>\s*<a href="([^"]+)">[^<]+</a></p>', body)
        if link:
            address = repo_url or html.unescape(link[1])
            if repo_url or address.startswith(("http:", "https:")):
                body = body.replace(link[0], repository(address))
        elif repo_url and "<h2>参考文献</h2>" in body:
            parts = urlsplit(repo_url)
            if parts.scheme not in ("https", "http") or not parts.hostname or parts.username:
                raise ValueError("Provide a public HTTP(S) repository URL without credentials")
            url = html.escape(repo_url)
            body = body.replace(
                "<h2>参考文献</h2>",
                f'<p class="repository"><strong>代码仓库</strong>　<a href="{url}">{url}</a></p>'
                "<h2>参考文献</h2>",
            )
        sections.append(f"<section>{body}</section>")
    return "\n".join(sections)


def render(source, output, regular=None, bold=None, *, full=False, repo_url=None):
    text = source.read_text(encoding="utf-8")
    md = MarkdownIt("commonmark", {"html": False, "typographer": False}).enable("table")
    css = (DOCS / ("print_full.css" if full else "print.css")).read_text(encoding="utf-8")
    loop_report = not full and source.name == "report_v3.md"
    if loop_report:
        css += (DOCS / "print_loop.css").read_text(encoding="utf-8")
    for path, weight in ((regular, 400), (bold, 700)):
        if path:
            if not path.is_file():
                raise FileNotFoundError(path)
            css += (
                "@font-face {font-family: LocalCJK;"
                f"src:url('{path.resolve().as_uri()}');font-weight:{weight};}}\n"
            )
    title = html.escape(text.splitlines()[0].lstrip("# "))
    body = md.render(text) if full else article(text, md, repo_url)
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
        <meta name="author" content="RSI-MSA"><title>{title}</title><style>{css}</style></head>
        <body>{body}</body></html>"""
    pdf = HTML(string=document, base_url=str(source.resolve().parent)).render(
        font_config=FontConfiguration()
    )
    data = pdf.write_pdf()
    if not full and source.resolve() in {
        DOCS / "report.md",
        DOCS / "report_v2.md",
        DOCS / "report_v3.md",
    }:
        with pymupdf.open(stream=data, filetype="pdf") as check:
            expected = 5 if loop_report else 6
            if len(check) != expected:
                raise ValueError(f"Expected {expected} pages, got {len(check)}. Check layout.")
            for page, heading in zip(check, re.findall(r"^## (\d+.+)$", text, re.M), strict=True):
                plain = "".join(page.get_text().split())
                if "".join(heading.split()) not in plain or "\ufffd" in plain:
                    raise ValueError(
                        f"Check the CJK fonts and pagination on page {page.number + 1}"
                    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print(f"{output}  {len(pdf.pages)} pages")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    version = p.add_mutually_exclusive_group()
    version.add_argument("--full", action="store_true", help="Typeset the original long report")
    version.add_argument("--v2", action="store_true", help="Typeset the paired follow-up study")
    version.add_argument("--v3", action="store_true", help="Typeset the proposal quality study")
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--regular", type=Path, help="Simplified Chinese body font")
    p.add_argument("--bold", type=Path, help="Simplified Chinese heading font")
    p.add_argument("--repo-url", help="Print or override the repository URL")
    a = p.parse_args()
    if a.full and a.repo_url:
        p.error("--repo-url is for the short article only")
    base = "report_full" if a.full else "report_v3" if a.v3 else "report_v2" if a.v2 else "report"
    render(
        a.source or DOCS / f"{base}.md",
        a.out or DOCS / f"{base}.pdf",
        a.regular,
        a.bold,
        full=a.full,
        repo_url=a.repo_url,
    )

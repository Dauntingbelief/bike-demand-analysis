"""Convert report.md to report.pdf using an installed Chrome, Edge or Chromium."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent

CSS = """
@page { size: A4; margin: 20mm 19mm 18mm;
        @bottom-center { content: counter(page); font: 9pt Arial; color: #666; } }
body { font: 10.5pt/1.5 Georgia, "Times New Roman", serif; color: #191919; }
h1 { font: bold 19pt/1.25 Arial, sans-serif; margin: 0 0 14pt; }
h2 { font: bold 13.5pt Arial, sans-serif; margin: 18pt 0 6pt; break-after: avoid; }
h3 { font: bold 11pt Arial, sans-serif; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 8pt; orphans: 3; widows: 3; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 12pt;
        font: 9pt/1.35 Arial, sans-serif; break-inside: avoid; }
th { border-bottom: 1.2pt solid #191919; }
th, td { padding: 4pt 6pt; vertical-align: top; }
td { border-bottom: 0.5pt solid #ccc; }
p:has(+ table) { font: 9pt/1.4 Arial, sans-serif; color: #444; break-after: avoid; margin: 8pt 0 2pt; }
p:has(+ table) em { font-style: normal; }
figure { margin: 10pt 0 12pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 88mm; }
h2:last-of-type ~ p { font-size: 9pt; line-height: 1.35; margin-bottom: 5pt; }  /* references */
figcaption { font: 9pt/1.4 Arial, sans-serif; color: #444; text-align: left; margin-top: 4pt; }
a { color: #1b64be; text-decoration: none; overflow-wrap: anywhere; }
code { font: 9pt Consolas, monospace; }
"""


def find_browser() -> str | None:
    for name in ["google-chrome", "chromium", "chromium-browser", "chrome", "msedge"]:
        if shutil.which(name):
            return shutil.which(name)
    folders = [os.environ.get(k, "") for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    places = [Path(f) / p for f in folders if f for p in
              ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe")]
    places.append(Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))
    return next((str(p) for p in places if p.exists()), None)


def to_html(text: str) -> str:
    body = markdown.markdown(text, extensions=["tables", "md_in_html"])
    # An image followed by an italic caption becomes one figure, so they stay together.
    lines = []
    for block in body.split("\n"):
        if block.startswith("<p><img"):
            block = "<figure>" + block[3:].removesuffix("</p>")
        elif block.startswith("<em>Figure") and lines and lines[-1].startswith("<figure>"):
            caption = block.removeprefix("<em>").removesuffix("</p>").removesuffix("</em>")
            block = f"<figcaption>{caption}</figcaption></figure>"
        lines.append(block)
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>Hourly bike-share demand</title><style>{CSS}</style></head>"
            f"<body>{chr(10).join(lines)}</body></html>")


def build() -> None:
    browser = find_browser()
    if browser is None:
        sys.exit("Chrome, Edge or Chromium is needed to build report.pdf")
    page, pdf = HERE / "report.html", HERE / "report.pdf"
    page.write_text(to_html((HERE / "report.md").read_text(encoding="utf-8")), encoding="utf-8")
    pdf.unlink(missing_ok=True)
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            subprocess.run(
                [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                 f"--user-data-dir={profile}", f"--print-to-pdf={pdf}", page.as_uri()],
                check=True, capture_output=True, timeout=120,
            )
    finally:
        page.unlink()
    if not pdf.exists():
        sys.exit("The browser did not produce report.pdf")
    print(f"Built {pdf.name}")


if __name__ == "__main__":
    build()

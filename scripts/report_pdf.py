"""Print docs/TECHNICAL_REPORT.md to a PDF with the Chrome that is already on this computer.

Usage:  pip install markdown && python -m scripts.report_pdf
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from utils.config import resolve_path

SOURCE = "docs/TECHNICAL_REPORT.md"
CHROME = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium")
STYLE = """
@page { size: A4; margin: 18mm 17mm }
body { font: 10pt/1.45 Georgia, serif; color: #111 }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 4pt } h2 { font-size: 13pt; margin: 16pt 0 4pt }
h3 { font-size: 11pt; margin: 10pt 0 2pt } h1, h2, h3 { font-family: Helvetica, Arial, sans-serif; break-after: avoid }
table { border-collapse: collapse; width: 100%; font: 8pt/1.3 Helvetica, Arial, sans-serif; margin: 8pt 0 }
th, td { border-bottom: .5pt solid #bbb; padding: 2.5pt 5pt; text-align: left } th { border-bottom: 1pt solid #111 }
tr { break-inside: avoid } a { color: #0b5c54; text-decoration: none } code { font-size: 8.5pt }
"""


def main() -> None:
    import markdown

    source = resolve_path(SOURCE)
    body = markdown.markdown(source.read_text(), extensions=["tables", "sane_lists"])
    title = source.read_text().splitlines()[0].lstrip("# ")
    out = source.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "report.html"
        page.write_text(f"<!doctype html><html lang='en'><meta charset='utf-8'><title>{title}</title>"
                        f"<style>{STYLE}</style><body>{body}</body></html>")
        for chrome in CHROME:
            try:
                subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                                f"--user-data-dir={folder}/profile", f"--print-to-pdf={out}", page.as_uri()],
                               check=True, capture_output=True, timeout=60)
                print("Wrote", out)
                return
            except FileNotFoundError:
                continue
    raise SystemExit("Chrome was not found, so no PDF was made.")


if __name__ == "__main__":
    main()

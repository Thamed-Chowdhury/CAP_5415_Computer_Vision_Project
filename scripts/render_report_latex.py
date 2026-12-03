#!/usr/bin/env python3
"""Convert the long report (report/report.md) to LaTeX (report/main.tex) and compile report/report.pdf with xelatex.

Usage: python scripts/render_report_latex.py
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
SOURCE = REPORT / "report.md"
TEX = REPORT / "main.tex"


def protect(pattern: str, text: str, render, saved: list[str]) -> str:
    """Replace every match of `pattern` with a placeholder, and keep the rendered text in `saved` to put back later.
    """
    def replace(match: re.Match[str]) -> str:
        """Render one match, store it, and return its placeholder."""
        saved.append(render(match))
        return f"ZZPLACEHOLDER{len(saved) - 1}ZZ"

    return re.sub(pattern, replace, text)


def inline(text: str) -> str:
    """Convert the inline Markdown used in the report (bold, italics, code, links) to LaTeX."""
    saved: list[str] = []
    text = protect(r"`([^`]+)`", text, lambda m: r"\texttt{" + escape(m.group(1)) + "}", saved)
    def render_link(match: re.Match[str]) -> str:
        """Turn a Markdown link into a LaTeX link."""
        label, url = match.group(1), match.group(2)
        if label.startswith("github.com/"):
            return r"\url{" + url + "}"
        return r"\href{" + url + "}{" + escape(label) + "}"

    text = protect(r"\[([^\]]+)\]\((https?://[^)]+)\)", text, render_link, saved)
    text = protect(
        r"<(https?://[^>]+)>", text, lambda m: r"\url{" + m.group(1) + "}", saved
    )
    text = protect(r"\*\*([^*]+)\*\*", text, lambda m: r"\textbf{" + inline(m.group(1)) + "}", saved)
    text = protect(r"(?<!\*)\*([^*]+)\*(?!\*)", text, lambda m: r"\emph{" + inline(m.group(1)) + "}", saved)
    text = escape(text)
    for i, value in enumerate(saved):
        text = text.replace(f"ZZPLACEHOLDER{i}ZZ", value)
    return text


def escape(text: str) -> str:
    """Escape the characters that have a special meaning in LaTeX."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "≥": r"$\geq$",
        "≤": r"$\leq$",
        "→": r"$\rightarrow$",
        "►": r"$\rightarrow$",
        "×": r"$\times$",
        "±": r"$\pm$",
        "≈": r"$\approx$",
        "°": r"$^{\circ}$",
        "−": r"$-$",
    }
    return "".join(replacements.get(char, char) for char in text)


def strip_number(title: str) -> str:
    """Remove a section number such as '3.2' or 'A1' from a heading."""
    return re.sub(r"^(?:\d+(?:\.\d+)*|A\d+)\.?(?:\s+)", "", title).strip()


def heading_text(title: str) -> str:
    """Return heading text that is safe to use in PDF bookmarks."""
    return inline(strip_number(title).replace("%", " percent"))


def table_to_latex(lines: list[str]) -> str:
    """Convert a Markdown table to a LaTeX table."""
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    if len(rows) > 1 and all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows[1]):
        rows.pop(1)
    columns = max(len(row) for row in rows)
    for row in rows:
        row.extend([""] * (columns - len(row)))
    spec = "l" * columns
    out = [r"\begin{center}", r"\scriptsize", r"\resizebox{\textwidth}{!}{%", rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
    for index, row in enumerate(rows):
        out.append(" & ".join(inline(cell) for cell in row) + r" \\")
        if index == 0:
            out.append(r"\midrule")
    out.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{center}"])
    return "\n".join(out)


def convert(markdown: str) -> str:
    """Convert the whole Markdown report to a LaTeX document."""
    lines = markdown.splitlines()
    body: list[str] = []
    paragraph: list[str] = []
    in_code = False
    list_kind: str | None = None
    in_abstract = False
    appendix_started = False
    started = False
    index = 0

    def flush_paragraph() -> None:
        """Write the collected lines as one paragraph."""
        nonlocal paragraph
        if paragraph:
            body.append(inline(" ".join(part.strip() for part in paragraph)))
            body.append("")
            paragraph = []

    def close_list() -> None:
        """End the current list, if one is open."""
        nonlocal list_kind
        if list_kind:
            body.append(rf"\end{{{list_kind}}}")
            body.append("")
            list_kind = None

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not started:
            if stripped == "## Abstract":
                started = True
            else:
                index += 1
                continue

        if stripped.startswith("```"):
            flush_paragraph()
            close_list()
            if in_code:
                body.append(r"\end{verbatim}")
                body.append(r"\end{scriptsize}")
                body.append("")
            else:
                body.append(r"\begin{scriptsize}")
                body.append(r"\begin{verbatim}")
            in_code = not in_code
            index += 1
            continue
        if in_code:
            body.append(line)
            index += 1
            continue

        image = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", stripped)
        if image:
            flush_paragraph()
            close_list()
            caption = image.group(1)
            if index + 1 < len(lines) and re.fullmatch(r"\*.+\*", lines[index + 1].strip()):
                caption = lines[index + 1].strip()[1:-1]
                index += 1
            body.extend(
                [
                    r"\begin{figure}[H]",
                    r"\centering",
                    r"\includegraphics[width=0.98\textwidth,height=0.82\textheight,keepaspectratio]{" + image.group(2) + "}",
                    r"\caption{" + inline(caption) + "}",
                    r"\end{figure}",
                    "",
                ]
            )
            index += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            close_list()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|") and lines[index].strip().endswith("|"):
                table_lines.append(lines[index])
                index += 1
            body.append(table_to_latex(table_lines))
            body.append("")
            continue

        heading = re.fullmatch(r"(#{1,4})\s+(.+)", stripped)
        if heading:
            flush_paragraph()
            close_list()
            level = len(heading.group(1))
            title = heading.group(2)
            if level == 1:
                index += 1
                continue
            if title == "Abstract":
                body.append(r"\begin{abstract}")
                in_abstract = True
            else:
                if in_abstract:
                    body.append(r"\end{abstract}")
                    body.append("")
                    in_abstract = False
                if title.startswith("Appendix:"):
                    body.append(r"\appendix")
                    body.append(r"\section{" + heading_text(title.split(":", 1)[1].strip()) + "}")
                    appendix_started = True
                elif level == 2:
                    command = "section*" if title == "References" else "section"
                    body.append(rf"\{command}{{" + heading_text(title) + "}")
                    if title == "References":
                        body.append(r"\addcontentsline{toc}{section}{References}")
                elif level == 3:
                    body.append(r"\subsection{" + heading_text(title) + "}")
                else:
                    body.append(r"\subsubsection{" + heading_text(title) + "}")
                body.append("")
            index += 1
            continue

        if re.fullmatch(r"-{3,}", stripped):
            flush_paragraph()
            close_list()
            index += 1
            continue

        ordered = re.match(r"^(\d+)\.\s+(.+)", stripped)
        bullet = re.match(r"^-\s+(.+)", stripped)
        if ordered or bullet:
            flush_paragraph()
            wanted = "enumerate" if ordered else "itemize"
            if list_kind != wanted:
                close_list()
                body.append(rf"\begin{{{wanted}}}")
                list_kind = wanted
            content = (ordered or bullet).group(2 if ordered else 1)
            continuation = []
            lookahead = index + 1
            while lookahead < len(lines) and lines[lookahead].startswith("   ") and lines[lookahead].strip() and not lines[lookahead].lstrip().startswith(("- ", "1. ")):
                continuation.append(lines[lookahead].strip())
                lookahead += 1
            body.append(r"\item " + inline(" ".join([content, *continuation])))
            index = lookahead
            continue

        if not stripped:
            flush_paragraph()
            close_list()
            index += 1
            continue

        if stripped.startswith("> "):
            flush_paragraph()
            close_list()
            body.extend([r"\begin{quote}", inline(stripped[2:]), r"\end{quote}", ""])
            index += 1
            continue

        paragraph.append(stripped)
        index += 1

    flush_paragraph()
    close_list()
    if in_abstract:
        body.append(r"\end{abstract}")

    preamble = r"""\documentclass[11pt]{article}
\usepackage[english]{babel}
\usepackage[letterpaper,top=2cm,bottom=2cm,left=2.4cm,right=2.4cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{float}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage[colorlinks=true,allcolors=blue]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.55em}
\setlength{\emergencystretch}{3em}
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{3}
\title{How Far Can a Roadside Camera See?\\[0.4em]\large Distance-Based Evaluation of Vehicle Detection and Speed Estimation}
\author{Md Thamed Bin Zaman Chowdhury\\University of Central Florida\\CAP 5415: Computer Vision}
\date{November 2026}

\begin{document}
\maketitle
\begin{center}
\textbf{Project repository:} \url{https://github.com/Thamed-Chowdhury/CAP_5415_Computer_Vision_Project}\\
\textbf{Author's GitHub:} \url{https://github.com/Thamed-Chowdhury}
\end{center}
\tableofcontents
\clearpage
"""
    return preamble + "\n".join(body) + "\n\\end{document}\n"


def main() -> None:
    """Write main.tex and compile it twice, so the table of contents and links are correct."""
    TEX.write_text(convert(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    for suffix in ("aux", "out", "toc", "log"):
        (REPORT / f"report.{suffix}").unlink(missing_ok=True)
    for _ in range(2):
        subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "-jobname=report", "main.tex"],
            cwd=REPORT,
            check=True,
        )
    print(f"-> {TEX}")
    print(f"-> {REPORT / 'report.pdf'}")


if __name__ == "__main__":
    main()

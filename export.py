"""Export du compte rendu (Markdown produit par le LLM) en document Word (.docx)."""
import io
import re

from docx import Document
from docx.shared import Pt

# **gras**, __gras__, *italique*, `code` (le _souligné_ simple est ignoré : trop de faux positifs)
INLINE = re.compile(r"(\*\*.+?\*\*|__.+?__|\*[^*\s][^*]*?\*|`[^`]+?`)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
NUMBERED = re.compile(r"^(\s*)\d+[.)]\s+(.*)$")
RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _add_inline(paragraph, text):
    """Ajoute du texte à un paragraphe en interprétant gras, italique et code."""
    for part in INLINE.split(text):
        if not part:
            continue
        if (part.startswith("**") and part.endswith("**")) or (part.startswith("__") and part.endswith("__")):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            paragraph.add_run(part[1:-1]).font.name = "Courier New"
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            paragraph.add_run(part[1:-1]).italic = True
        else:
            paragraph.add_run(part)


def _plain(text):
    """Retire les marqueurs Markdown en ligne (pour les titres)."""
    return re.sub(r"\*\*|__|`|(?<!\w)\*|\*(?!\w)", "", text).strip()


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _list_style(base, indent):
    level = min(len(indent.replace("\t", "    ")) // 2, 2)
    return base if level == 0 else f"{base} {level + 1}"


def markdown_to_docx(markdown, title=None):
    """Convertit le Markdown en .docx et retourne les octets du fichier."""
    doc = Document()
    doc.styles["Normal"].font.size = Pt(11)
    if title:
        doc.add_heading(title, level=0)

    lines = markdown.replace("\r\n", "\n").split("\n")
    paragraph_lines = []

    def flush_paragraph():
        if paragraph_lines:
            _add_inline(doc.add_paragraph(), " ".join(paragraph_lines))
            paragraph_lines.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Bloc de code
        if stripped.startswith("```"):
            flush_paragraph()
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            run = doc.add_paragraph().add_run("\n".join(code))
            run.font.name = "Courier New"
            run.font.size = Pt(9.5)
            i += 1
            continue

        # Tableau : une ligne d'en-tête suivie d'une ligne de séparation |---|---|
        if "|" in stripped and i + 1 < len(lines) and TABLE_SEPARATOR.match(lines[i + 1]) and "-" in lines[i + 1]:
            flush_paragraph()
            rows = [_cells(stripped)]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_cells(lines[i]))
                i += 1
            width = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=width)
            table.style = "Table Grid"
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    paragraph = table.cell(r, c).paragraphs[0]
                    _add_inline(paragraph, cell)
                    if r == 0:
                        for run in paragraph.runs:
                            run.bold = True
            doc.add_paragraph()
            continue

        heading = HEADING.match(stripped)
        bullet = BULLET.match(line)
        numbered = NUMBERED.match(line)

        if not stripped:
            flush_paragraph()
        elif RULE.match(line):
            flush_paragraph()
        elif heading:
            flush_paragraph()
            doc.add_heading(_plain(heading.group(2)), level=min(len(heading.group(1)), 4))
        elif bullet:
            flush_paragraph()
            _add_inline(doc.add_paragraph(style=_list_style("List Bullet", bullet.group(1))), bullet.group(2))
        elif numbered:
            flush_paragraph()
            _add_inline(doc.add_paragraph(style=_list_style("List Number", numbered.group(1))), numbered.group(2))
        elif stripped.startswith(">"):
            flush_paragraph()
            _add_inline(doc.add_paragraph(style="Quote"), stripped.lstrip("> "))
        else:
            paragraph_lines.append(stripped)
        i += 1

    flush_paragraph()
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()

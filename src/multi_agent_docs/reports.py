"""Оба формата строятся из одной копии доступного пользователю результата."""
from io import BytesIO
import re
from threading import Lock
from xml.sax.saxutils import escape

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from font_roboto import Roboto, RobotoBold
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate

from .api_schemas import DocumentDetail

MIME = {"pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
VERDICTS = {"needs_review": "Требуется проверка человеком",
            "not_evaluated": "Итоговый отчёт не проверен",
            "no_flags": "Проверяющая модель не отметила замечаний"}
_pdf_lock = Lock()
pdfmetrics.registerFont(TTFont("Report", Roboto))
pdfmetrics.registerFont(TTFont("ReportBold", RobotoBold))


def _warnings(check, final=""):
    for label, values in (("Сомнительные утверждения", check.doubtful_claims),
                          ("Противоречия", check.contradictions)):
        for value in values:
            if value not in final:
                yield "Normal", f"{label} — {value}"


def _blocks(record):
    data = record.results
    review = data.final_review
    primary = data.fact_check
    yield "Title", "Анализ документа"
    yield "Normal", f"{record.filename}  —  № {record.id}, {record.created_at:%d.%m.%Y}"
    yield "Heading 1", "Проверка итогового отчёта"
    yield "Normal", VERDICTS[review.status if review else "not_evaluated"]
    if review:
        yield "Normal", review.verification_summary
        yield from _warnings(review)
    yield "Heading 1", "Краткое содержание"
    yield "Normal", data.summary
    yield "Heading 1", "Итоговый отчёт"
    yield "Normal", data.final
    yield "Heading 1", "Первичная проверка"
    yield "Normal", primary.verification_summary
    yield from _warnings(primary, data.final.partition("## Обязательные замечания Fact Checker")[2])
    yield "Normal", (f"Эвристическая оценка шаблонности текста — {primary.neuroslop.probability:.0%}. "
                     + primary.neuroslop.explanation)
    yield "Heading 1", "Анализ исходного текста"
    yield "Normal", data.analysis
    yield "Heading 1", "Расход токенов"
    usage = record.token_usage
    yield "Normal", f"Вход — {usage.input_tokens}, выход — {usage.output_tokens}, всего — {usage.total_tokens}."
    for name, count in usage.by_agent.items():
        yield "Normal", f"{name} — {count.total_tokens}"


def _paragraphs(record):
    for style, text in _blocks(record):
        for line in text.splitlines():
            line = re.sub(r"[\x00-\x08\x0b-\x1f\ufffe\uffff]", "", line).strip()
            if not line:
                continue
            heading = re.match(r"^#{1,6}\s+(.+)", line)
            if heading:
                yield "Heading 2", heading.group(1).replace("**", "")
            else:
                yield style, re.sub(r"\*\*(.+?)\*\*", r"\1", line)


def _word(blocks, stream):
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = Inches(1)
    section.top_margin = section.bottom_margin = Inches(1)
    for name, size in (("Normal", 12), ("Title", 19), ("Heading 1", 15), ("Heading 2", 13), ("Footer", 10)):
        style = doc.styles[name]
        for font in style.element.xpath("./w:rPr/w:rFonts"):
            for key in list(font.attrib):
                if "theme" in key.lower():
                    del font.attrib[key]
        for border in style.element.xpath("./w:pPr/w:pBdr"):
            border.getparent().remove(border)
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.bold = size > 12
        style.paragraph_format.line_spacing = 1.1
        style.paragraph_format.space_before = Pt(12 if name.startswith("Heading") else 0)
        style.paragraph_format.space_after = Pt(6)
    footer = section.footer.paragraphs[0]
    footer.alignment = 1
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    for name, line in blocks:
        doc.add_paragraph(line, style=name)
    doc.save(stream)


def _pdf(blocks, stream):
    def page(canvas, doc):
        canvas.setFont("Report", 9)
        canvas.setFillColorRGB(.32, .39, .44)
        canvas.drawCentredString(letter[0] / 2, 36, str(doc.page))

    styles = {name: ParagraphStyle(name, fontName="ReportBold" if size > 11 else "Report",
              textColor="#124F49" if size > 11 else "#202E39", fontSize=size, leading=size * 1.38,
              spaceBefore=10 if size > 11 else 0, spaceAfter=6, keepWithNext=size > 11)
              for name, size in (("Title", 23), ("Heading 1", 15), ("Heading 2", 12), ("Normal", 11))}
    doc = SimpleDocTemplate(stream, pagesize=letter, title="Анализ документа",
                            topMargin=54, bottomMargin=56, leftMargin=56, rightMargin=56)
    with _pdf_lock:
        doc.build([Paragraph(escape(line), styles[name]) for name, line in blocks],
                  onFirstPage=page, onLaterPages=page)


def export_report(record: DocumentDetail, fmt: str) -> bytes:
    if not record.results or record.status.value != "completed":
        raise ValueError("Отчёт ещё не готов")
    stream = BytesIO()
    {"pdf": _pdf, "docx": _word}[fmt](_paragraphs(record), stream)
    return stream.getvalue()

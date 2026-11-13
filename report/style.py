"""Paragraph styles, figures, tables and boxes of the report (reportlab)."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, Table, TableStyle

import matplotlib  # noqa: E402  (fonts with Greek letters and maths symbols)

TTF = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(TTF / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(TTF / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(TTF / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", str(TTF / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="DV", fontSize=9.3, leading=13.2, spaceAfter=5)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=13, bulletIndent=3, spaceAfter=2.5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10.5, spaceAfter=0)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.2, leading=11, textColor=colors.HexColor("#333333"),
                     spaceBefore=3, spaceAfter=10)
H1 = ParagraphStyle("h1", parent=BODY, fontName="DV-B", fontSize=15, leading=19, spaceBefore=4, spaceAfter=8,
                    textColor=colors.HexColor("#123b6b"))
H2 = ParagraphStyle("h2", parent=BODY, fontName="DV-B", fontSize=11.2, leading=15, spaceBefore=9, spaceAfter=4,
                    textColor=colors.HexColor("#123b6b"))
TITLE = ParagraphStyle("title", parent=BODY, fontName="DV-B", fontSize=20, leading=26, alignment=TA_CENTER,
                       spaceAfter=6, textColor=colors.HexColor("#123b6b"))
SUB = ParagraphStyle("sub", parent=BODY, fontSize=10.5, leading=15, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"))
BOX = ParagraphStyle("box", parent=BODY, fontSize=9.2, leading=13)
W = letter[0] - 1.5 * inch


def P(t, st=BODY):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def fig(path, caption, width=W, maxh=8.3 * inch):
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    sc = min(width / w, maxh / h)
    return KeepTogether([Image(str(path), width=w * sc, height=h * sc), P(caption, CAP)])


def table(rows, widths, header=1, zebra=True, font=8.2, bold_rows=(), extra=()):
    st = ParagraphStyle("tc", parent=SMALL, fontSize=font, leading=font + 2.6)
    sth = ParagraphStyle("th", parent=st, fontName="DV-B")
    data = [[Paragraph(str(c), sth if (r < header or r in bold_rows) else st) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=header)
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, header - 1), (-1, header - 1), 0.8, colors.black),
             ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
             ("BACKGROUND", (0, 0), (-1, header - 1), colors.HexColor("#e6eef7"))]
    if zebra:
        for r in range(header, len(rows)):
            if (r - header) % 2 == 1:
                style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f5f5f5")))
    t.setStyle(TableStyle(style + list(extra)))
    return t


def keybox(paras, color="#eef4fb"):
    t = Table([[paras]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)),
                           ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#9db7d5")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t

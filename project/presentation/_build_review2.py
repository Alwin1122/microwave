"""Second review: plain language, large figures, formulas drawn as images.

The story stops at tumour detection. The last project step is the write-up
and the journal paper, which are still in progress.
"""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from lxml import etree
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(r"C:\Users\kriya\OneDrive\Desktop\recon\microwave\project")
PRES = ROOT / "presentation"
SRC = PRES / "MICROWAVE IMAGING FRAMEWORK.pptx"
DST = PRES / "BreaWave Second Review 8.pptx"
WORK = PRES / "_build"
MEDIA = WORK / "media"
ART = WORK / "art"
SUMMARY = ROOT / "results" / "beamformer" / "sweep" / "summary.json"
SLIDES = ROOT / "results" / "slides"
CHARTS = ROOT / "results" / "classification"

NAVY = RGBColor(0x16, 0x23, 0x3F)
GOLD = RGBColor(0xE8, 0xA3, 0x3D)
BLACK = RGBColor(0x16, 0x1A, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0x3A, 0x45, 0x58)
ROW = RGBColor(0xF4, 0xF7, 0xFB)
GREEN = RGBColor(0xD9, 0xEF, 0xE4)
FONT = "Calibri"
IN = 914400

LEFT = int(0.55 * IN)
WIDTH = int(18.9 * IN)
KICKER_TOP = int(0.32 * IN)
TITLE_TOP = int(0.62 * IN)
RULE_TOP = int(1.48 * IN)
BODY = int(1.68 * IN)
BOTTOM = int(10.85 * IN)


def _latin(run, bold, italic):
    r_pr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:cs", "a:ea"):
        node = r_pr.find(qn(tag))
        if node is None:
            node = etree.SubElement(r_pr, qn(tag))
        node.set("typeface", FONT)
    run.font.bold = bold
    run.font.italic = italic


def add_runs(paragraph, text, size, color, bold=False, italic=False):
    for index, part in enumerate(text.split("**")):
        if part == "":
            continue
        run = paragraph.add_run()
        run.text = part
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.color.rgb = color
        is_bold = True if index % 2 else bold
        run.font.italic = italic
        _latin(run, is_bold, italic)


def style_body(paragraph, bullet, size, before=4, after=10, leading=None):
    leading = leading or int(size + 10)
    p_pr = paragraph._p.get_or_add_pPr()
    p_pr.set("algn", "l")
    if bullet:
        p_pr.set("marL", "280000")
        p_pr.set("indent", "-220000")
        bu = etree.SubElement(p_pr, qn("a:buFont"))
        bu.set("typeface", "Arial")
        ch = etree.SubElement(p_pr, qn("a:buChar"))
        ch.set("char", "•")
    else:
        p_pr.set("marL", "0")
        p_pr.set("indent", "0")
        etree.SubElement(p_pr, qn("a:buNone"))
    ln = etree.SubElement(p_pr, qn("a:lnSpc"))
    etree.SubElement(ln, qn("a:spcPts")).set("val", str(int(leading * 100)))
    if before:
        bef = etree.SubElement(p_pr, qn("a:spcBef"))
        etree.SubElement(bef, qn("a:spcPts")).set("val", str(int(before * 100)))
    if after:
        aft = etree.SubElement(p_pr, qn("a:spcAft"))
        etree.SubElement(aft, qn("a:spcPts")).set("val", str(int(after * 100)))


class Box:
    def __init__(self, slide, left, top, width, height):
        shape = slide.shapes.add_textbox(Emu(int(left)), Emu(int(top)), Emu(int(width)), Emu(int(height)))
        self.tf = shape.text_frame
        self.tf.word_wrap = True
        self.tf.auto_size = None
        self.tf.margin_left = Emu(40000)
        self.tf.margin_right = Emu(40000)
        self.tf.margin_top = Emu(20000)
        self.tf.margin_bottom = Emu(20000)
        self.first = True

    def add(self, text, size=26, bullet=True, bold=False, color=BLACK, italic=False, before=2, after=12, leading=None):
        paragraph = self.tf.paragraphs[0] if self.first else self.tf.add_paragraph()
        self.first = False
        add_runs(paragraph, text, size, color, bold=bold, italic=italic)
        style_body(paragraph, bullet, size, before=before, after=after, leading=leading or int(size + 12))


def drop_placeholders(slide):
    for shape in list(slide.placeholders):
        shape._element.getparent().remove(shape._element)


def new_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    drop_placeholders(slide)
    return slide


def header(slide, kicker, title, compact=False):
    if compact:
        k = Box(slide, LEFT, int(0.16 * IN), WIDTH, int(0.28 * IN))
        k.add(kicker, size=16, bullet=False, bold=True, after=0, leading=18)
        t = Box(slide, LEFT, int(0.40 * IN), WIDTH, int(0.48 * IN))
        t.add(title, size=30, bullet=False, bold=True, after=0, leading=34)
        rule = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Emu(LEFT), Emu(int(0.96 * IN)), Emu(WIDTH), Emu(14000)
        )
        rule.fill.solid()
        rule.fill.fore_color.rgb = NAVY
        rule.line.fill.background()
        return int(1.12 * IN)
    k = Box(slide, LEFT, KICKER_TOP, WIDTH, int(0.32 * IN))
    k.add(kicker, size=18, bullet=False, bold=True, after=0, leading=22)
    size = 34 if len(title) > 46 else 40
    t = Box(slide, LEFT, TITLE_TOP, WIDTH, int(0.78 * IN))
    t.add(title, size=size, bullet=False, bold=True, after=0, leading=46)
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(LEFT), Emu(RULE_TOP), Emu(WIDTH), Emu(16000))
    rule.fill.solid()
    rule.fill.fore_color.rgb = NAVY
    rule.line.fill.background()
    return BODY


def prose(slide, items, top=BODY, size=26, height=None):
    height = height or (BOTTOM - top)
    box = Box(slide, LEFT, top, WIDTH, height)
    for item in items:
        box.add(item, size=size, bullet=True, after=6, leading=int(size + 6))
    return box


def prose_spread(slide, items, size=28):
    """Even bands down the slide, so a short list does not sit in a band of empty space."""
    span = BOTTOM - BODY
    band = span / len(items)
    for index, item in enumerate(items):
        box = Box(slide, LEFT, BODY + int(index * band), WIDTH, int(band) - int(0.06 * IN))
        box.add(item, size=size, bullet=True, after=0, leading=int(size + 14))


def place(slide, path, left, top, max_w, max_h):
    im = PILImage.open(path)
    aspect = im.width / im.height
    w, h = max_w, max_w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect
    x = left + (max_w - w) / 2
    slide.shapes.add_picture(str(path), Emu(int(x)), Emu(int(top)), Emu(int(w)), Emu(int(h)))
    return int(top + h)


def place_pair(slide, left_path, right_path, top, max_w, max_h, gap=0.28):
    """Two pictures, one shared height, together filling the row."""
    a = PILImage.open(left_path)
    b = PILImage.open(right_path)
    ar, br = a.width / a.height, b.width / b.height
    gap_emu = int(gap * IN)
    height = min(max_h, (max_w - gap_emu) / (ar + br))
    w1, w2 = height * ar, height * br
    x = LEFT + (max_w - (w1 + gap_emu + w2)) / 2
    slide.shapes.add_picture(str(left_path), Emu(int(x)), Emu(int(top)), Emu(int(w1)), Emu(int(height)))
    slide.shapes.add_picture(str(right_path), Emu(int(x + w1 + gap_emu)), Emu(int(top)), Emu(int(w2)), Emu(int(height)))
    return int(top + height)


def shade(cell, color):
    cell.fill.solid()
    cell.fill.fore_color.rgb = color


def write_cell(cell, text, size, color, bold=False, fill=None):
    cell.text = ""
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Emu(100000)
    cell.margin_right = Emu(80000)
    cell.margin_top = Emu(60000)
    cell.margin_bottom = Emu(60000)
    paragraph = cell.text_frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.LEFT
    add_runs(paragraph, text, size, color, bold=bold)
    style_body(paragraph, False, size, before=0, after=0, leading=int(size + 6))
    if fill is not None:
        shade(cell, fill)


def add_table(slide, headers, rows, widths, top, font=20, highlight=None, row_height=None):
    highlight = highlight or set()
    row_height = row_height or int(0.72 * IN)
    n = len(rows) + 1
    shape = slide.shapes.add_table(n, len(headers), Emu(LEFT), Emu(int(top)), Emu(sum(widths)), Emu(row_height * n))
    table = shape.table
    for i, w in enumerate(widths):
        table.columns[i].width = Emu(w)
    for c, h in enumerate(headers):
        write_cell(table.cell(0, c), h, font, WHITE, bold=True, fill=NAVY)
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            fill = GREEN if r in highlight else (ROW if r % 2 == 0 else None)
            write_cell(table.cell(r, c), value, font, BLACK, bold=r in highlight, fill=fill)
    for row in table.rows:
        row.height = Emu(row_height)
    return top + row_height * n


def delete_slide(prs, index):
    sld = prs.slides._sldIdLst
    node = sld[index]
    prs.part.drop_rel(node.get(qn("r:id")))
    sld.remove(node)


def retitle(prs):
    for shape in prs.slides[0].shapes:
        if not shape.has_text_frame:
            continue
        for paragraph in shape.text_frame.paragraphs:
            for run in paragraph.runs:
                if run.text.strip() == "FIRST REVIEW":
                    run.text = "SECOND REVIEW"
                elif run.text.startswith("An Intelligent") or run.text.startswith("Retuned"):
                    run.text = "Picture settings retuned, and tumour detection"


def save_eq(path, lines, fontsize=36):
    """One figure per line, then stacked. Fractions no longer collide."""
    pieces = []
    for line in lines:
        fig = plt.figure(figsize=(14.2, 1.05), dpi=200)
        fig.patch.set_facecolor("#FFFdf8")
        fig.text(0.5, 0.5, line, ha="center", va="center", fontsize=fontsize, color="#16233F")
        buf = io.BytesIO()
        fig.savefig(buf, bbox_inches="tight", pad_inches=0.16, facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        pieces.append(PILImage.open(buf).convert("RGB"))
    gap, pad = 10, 36
    width = max(piece.width for piece in pieces)
    height = pad * 2 + sum(piece.height for piece in pieces) + gap * (len(pieces) - 1)
    canvas = PILImage.new("RGB", (width, height), "#FFFdf8")
    y = pad
    for piece in pieces:
        canvas.paste(piece, ((width - piece.width) // 2, y))
        y += piece.height + gap
    # A tall stack would sit as a small card. Pad the sides so the block uses the slide width
    # without shrinking the symbols.
    if width / height < 3.3:
        wide = int(height * 3.3)
        framed = PILImage.new("RGB", (wide, height), "#FFFdf8")
        framed.paste(canvas, ((wide - width) // 2, 0))
        canvas = framed
    canvas.save(path)


def save_flow(path):
    """Same flowchart as the first review. After tumour detection the next box is documentation."""
    W, H = 16.6, 7.15
    fig, ax = plt.subplots(figsize=(W, H), dpi=180)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.add_patch(plt.Rectangle((0.06, 0.06), W - 0.12, H - 0.12, fill=False, edgecolor="#111111", linewidth=1.3, zorder=1))

    ink = "#1C2430"
    arrow_c = "#1B2744"

    def box(x, y, w, h, num, text, color):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.10",
            facecolor="white", edgecolor=color, linewidth=2.15, zorder=2,
        ))
        if num:
            cx, cy = x + 0.38, y + h - 0.02
            ax.add_patch(plt.Circle((cx, cy), 0.26, facecolor=color, edgecolor="white", linewidth=1.3, zorder=4))
            ax.text(cx, cy, str(num), ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white", fontname="Calibri", zorder=5)
        ax.text(x + w / 2, y + h * 0.46, text, ha="center", va="center", fontsize=12.5,
                color=ink, fontname="Calibri", linespacing=1.2, zorder=3)

    def harrow(x1, x2, y):
        ax.add_patch(FancyArrowPatch(
            (x1, y), (x2, y), arrowstyle="-|>", mutation_scale=13,
            color=arrow_c, linewidth=1.55, zorder=3, shrinkA=0, shrinkB=0,
        ))

    left, gap = 0.32, 0.20
    bh = 1.82
    y1 = 4.55
    w1 = (W - 2 * left - 5 * gap) / 6
    xs = [left + i * (w1 + gap) for i in range(6)]
    row1 = [
        (None, "Input\nData", "#243044"),
        (1, "1. Data Acquisition\n& Validation", "#3A5694"),
        (2, "2. Signal\nPreprocessing", "#2E7580"),
        (3, "3. Frequency-to-Time\nConversion", "#3A7A78"),
        (4, "4. Initial Image\nReconstruction", "#3E7A3C"),
        (5, "5. Quality Assessment\n& Beamformer Selection", "#2C6B34"),
    ]
    for x, (num, text, color) in zip(xs, row1):
        box(x, y1, w1, bh, num, text, color)
    mid = y1 + bh * 0.46
    for i in range(5):
        harrow(xs[i] + w1 + 0.02, xs[i + 1] - 0.02, mid)

    y2 = 0.72
    w2 = (W - 2 * left - 3 * gap) / 4
    xs2 = [left + i * (w2 + gap) for i in range(4)]
    row2 = [
        (6, "6. Suspicious Region\nLocalization", "#7A3E78"),
        (7, "7. ROI High-Resolution\nReconstruction", "#C17A32"),
        (8, "8. Tumor\nDetection", "#A83268"),
        (None, "Documentation", "#355478"),
    ]
    for x, (num, text, color) in zip(xs2, row2):
        box(x, y2, w2, bh, num, text, color)
    mid2 = y2 + bh * 0.46
    for i in range(3):
        harrow(xs2[i] + w2 + 0.02, xs2[i + 1] - 0.02, mid2)

    rail = (y1 + y2 + bh) / 2
    x_drop = xs[5] + w1 * 0.78
    x_land = xs2[0] + w2 * 0.50
    ax.plot([x_drop, x_drop, x_land], [y1, rail, rail], color=arrow_c, lw=1.55, solid_capstyle="butt", zorder=3)
    ax.add_patch(FancyArrowPatch(
        (x_land, rail), (x_land, y2 + bh + 0.02), arrowstyle="-|>", mutation_scale=13,
        color=arrow_c, linewidth=1.55, zorder=3, shrinkA=0, shrinkB=0,
    ))

    fig.savefig(path, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def save_steps(path):
    """The child steps inside tumour detection, large enough to fill a slide."""
    fig, ax = plt.subplots(figsize=(18.6, 5.2), dpi=170)
    ax.set_xlim(0, 18.6)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    steps = [
        ("1", "Calibrate", "Empty chamber off.\nA follow-up also subtracts\nearlier healthy scans."),
        ("2", "Breast window", "Keep 0.71 ns to 5.71 ns.\nDrop the antenna\nand what is past the breast."),
        ("3", "Summaries", "Energy, disagreement,\nand the picture peak.\nThe old rule is only an input."),
        ("4", "Reader", "First scan: a forest.\nFollow-up: logistic\nregression."),
        ("5", "Yes or no", "The cut is chosen on\npractice phantoms only.\nSaved cuts 0.51 and 0.66."),
    ]
    w, h, gap = 3.45, 4.5, 0.22
    colors = ["#2F6FED", "#1F8A70", "#1A7A8C", "#16233F", "#C4842A"]
    for i, ((num, title, body), color) in enumerate(zip(steps, colors)):
        x = 0.15 + i * (w + gap)
        face = "#16233F" if i == 3 else "white"
        ink = "white" if i == 3 else "#16233F"
        ax.add_patch(FancyBboxPatch((x, 0.25), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    facecolor=face, edgecolor=color, linewidth=2.6))
        ax.add_patch(plt.Circle((x + w / 2, 4.15), 0.34, facecolor="#E8A33D" if i == 3 else color, edgecolor="none"))
        ax.text(x + w / 2, 4.15, num, ha="center", va="center", fontsize=15, fontweight="bold",
                color="#16233F" if i == 3 else "white", fontname="Calibri")
        ax.text(x + w / 2, 3.45, title, ha="center", va="center", fontsize=16, fontweight="bold",
                color=ink, fontname="Calibri")
        ax.text(x + w / 2, 1.85, body, ha="center", va="center", fontsize=13, color=ink,
                fontname="Calibri", linespacing=1.3)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + w, 2.5), (x + w + gap, 2.5), arrowstyle="-|>",
                                         mutation_scale=14, color="#16233F", linewidth=1.5))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def save_curve(path, rows, winner, title, marks):
    xs = [r["value"] for r in rows]
    ys = [100 * r["overall"] for r in rows]
    fig, ax = plt.subplots(figsize=(15.8, 6.4), dpi=150)
    ax.plot(xs, ys, color="#16233F", lw=2.8, marker="o", ms=6)
    ax.axvline(winner, color="#2E8B57", ls="--", lw=2, label=f"Kept  {winner:.2f}")
    for value, label in marks:
        y = ys[min(range(len(xs)), key=lambda i: abs(xs[i] - value))]
        ax.scatter([value], [y], s=70, zorder=4, color="#E8A33D")
        ax.annotate(label, (value, y), textcoords="offset points", xytext=(8, 10), fontsize=12, color="#3A4558")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(48, 74)
    ax.set_xlabel("Value we tried", fontsize=14)
    ax.set_ylabel("Score out of 100", fontsize=14)
    ax.set_title(title, fontsize=18, color="#16233F", loc="left", pad=12)
    ax.tick_params(labelsize=12)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=13, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_gantt(path):
    """Same chart as the first review. Unbuilt steps are gone. October: weeks 1–2 done, week 3 in progress, week 4 planned."""
    tasks = [
        "Problem Identification and\nFeasibility Analysis",
        "Literature Survey &\nRequirement Analysis",
        "Dataset Collection\n(UM-BMID) & Study",
        "Data Loading & Signal\nPreprocessing",
        "Frequency-to-Time\nConversion (IFFT)",
        "Image Reconstruction\n(DAS, DMAS, DMAS-D4)",
        "Tumor Detection\n& Analysis",
        "System Testing &\nPerformance Evaluation",
        "Documentation",
    ]
    # 16 weeks: Jul–Oct, four each. D = done, B = in progress, P = planned.
    marks = [
        "DD..............",
        "..D.............",
        "...D............",
        "....D...........",
        ".....DD.........",
        ".......D........",
        "........DD......",
        "............DD..",
        "..............BP",
    ]
    n = len(tasks)
    row_h = 0.68
    head_h = 0.74
    label_w = 3.55
    left = 0.15
    top = 0.95 + n * row_h + head_h
    width, height = 18.6, top + 0.22
    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    red, green, blue = "#E53935", "#43A047", "#1E88E5"
    grid_w = 18.3 - label_w
    cell_w = grid_w / 16
    months = [("Jul-26", 0, 4), ("Aug-26", 4, 4), ("Sep-26", 8, 4), ("Oct-26", 12, 4)]

    ax.add_patch(plt.Rectangle((left, top - head_h), label_w, head_h, facecolor="#F2F4F7", edgecolor="#9AA3B2", lw=0.6))
    ax.text(left + label_w / 2, top - head_h / 2, "Months", ha="center", va="center", fontsize=11, fontname="Calibri", color="#16233F")
    for name, start, span in months:
        x = left + label_w + start * cell_w
        ax.add_patch(plt.Rectangle((x, top - head_h / 2), span * cell_w, head_h / 2, facecolor="#F2F4F7", edgecolor="#9AA3B2", lw=0.6))
        ax.text(x + span * cell_w / 2, top - head_h / 4, name, ha="center", va="center", fontsize=11, fontweight="bold", fontname="Calibri")
        for w in range(span):
            xx = x + w * cell_w
            ax.add_patch(plt.Rectangle((xx, top - head_h), cell_w, head_h / 2, facecolor="#F7F8FA", edgecolor="#9AA3B2", lw=0.6))
            ax.text(xx + cell_w / 2, top - 3 * head_h / 4, f"week {w + 1}", ha="center", va="center", fontsize=8, fontname="Calibri")

    for i, (name, code) in enumerate(zip(tasks, marks)):
        y = top - head_h - (i + 1) * row_h
        ax.add_patch(plt.Rectangle((left, y), label_w, row_h, facecolor="white", edgecolor="#C5CDD8", lw=0.5))
        ax.text(left + 0.08, y + row_h / 2, name, ha="left", va="center", fontsize=9, fontname="Calibri", color="#16233F")
        for w, flag in enumerate(code):
            x = left + label_w + w * cell_w
            ax.add_patch(plt.Rectangle((x, y), cell_w, row_h, facecolor="white", edgecolor="#C5CDD8", lw=0.4))
            if flag == "D":
                ax.add_patch(plt.Rectangle((x + 0.04, y + row_h * 0.52), cell_w - 0.08, row_h * 0.38, facecolor=red, edgecolor="none"))
                ax.add_patch(plt.Rectangle((x + 0.04, y + 0.06), cell_w - 0.08, row_h * 0.38, facecolor=green, edgecolor="none"))
            elif flag == "B":
                ax.add_patch(plt.Rectangle((x + 0.04, y + row_h * 0.52), cell_w - 0.08, row_h * 0.38, facecolor=red, edgecolor="none"))
                ax.add_patch(plt.Rectangle((x + 0.04, y + 0.06), cell_w - 0.08, row_h * 0.38, facecolor=blue, edgecolor="none"))
            elif flag == "P":
                ax.add_patch(plt.Rectangle((x + 0.04, y + row_h * 0.52), cell_w - 0.08, row_h * 0.38, facecolor=red, edgecolor="none"))

    ly = 0.28
    ax.add_patch(plt.Rectangle((0.4, ly), 0.55, 0.28, facecolor=red, edgecolor="none"))
    ax.text(1.1, ly + 0.14, "Work Planned", va="center", fontsize=12, fontname="Calibri")
    ax.add_patch(plt.Rectangle((4.2, ly), 0.55, 0.28, facecolor=green, edgecolor="none"))
    ax.text(4.9, ly + 0.14, "Work Done", va="center", fontsize=12, fontname="Calibri")
    ax.add_patch(plt.Rectangle((8.0, ly), 0.55, 0.28, facecolor=blue, edgecolor="none"))
    ax.text(8.7, ly + 0.14, "Work in Progress", va="center", fontsize=12, fontname="Calibri")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def extract_media():
    if MEDIA.exists():
        shutil.rmtree(MEDIA)
    MEDIA.mkdir(parents=True)
    with zipfile.ZipFile(SRC) as z:
        for name in z.namelist():
            if name.startswith("ppt/media/"):
                (MEDIA / Path(name).name).write_bytes(z.read(name))


def make_art(summary):
    ART.mkdir(parents=True, exist_ok=True)
    save_flow(ART / "flow.png")
    save_gantt(ART / "gantt.png")
    save_steps(ART / "steps.png")
    save_eq(ART / "ifft.png", [r"$s(t) = \mathrm{IFFT}\{S(f)\}$"], fontsize=44)
    save_eq(ART / "delay.png", [
        r"$\tau_i = 2 \cdot \|a_i - p\| \;/\; c$",
        "Antenna i contributes the sample that comes back after this two-way wait.",
    ], fontsize=36)
    save_eq(ART / "select.png", [
        r"$\mathrm{score} = 0.35\,\mathrm{SNR} + 0.35\,\mathrm{SCR} + 0.20\,\mathrm{contrast} + 0.10\,(1 - \mathrm{time})$",
    ], fontsize=34)
    save_eq(ART / "roi.png", [
        r"$\mathrm{score} = (0.65\,\mathrm{peak} + 0.35\,\mathrm{mean})\times \mathrm{compactness}\times \mathrm{size}\times \mathrm{edge}$",
        r"$\mathrm{compactness} = \mathrm{area}\,/\,\mathrm{box} \qquad \mathrm{edge} = 0.65\ \mathrm{(border),\ else\ } 1$",
    ], fontsize=30)
    save_eq(ART / "constants.png", [
        r"$I_{\mathrm{DAS}} = \left(\sum_i |s_i|\right)\, CF^{\,\gamma} \qquad \gamma = 0.55$",
        r"$I_{\mathrm{DMAS}} = \sum_{i<j} \mathrm{sign}(s_i s_j^{*})\, |s_i s_j^{*}|^{\,\alpha} \qquad \alpha = 0.30$",
    ], fontsize=34)
    save_eq(ART / "das.png", [
        r"$\tau_i = 2 \cdot \| a_i - p \| \;/\; c$",
        r"$I = \left(\sum_i |s_i|\right)\; CF^{\,\gamma}$",
        r"$CF = \frac{\left|\sum_i s_i\right|^{2}}{N \sum_i |s_i|^{2}}$",
        r"$\gamma = 0.55$",
    ], fontsize=40)
    save_eq(ART / "dmas.png", [
        r"$I = \sum_{i<j} \mathrm{sign}(s_i s_j^{*})\; |s_i s_j^{*}|^{\,\alpha}$",
        r"$\alpha = 0.30$",
    ], fontsize=48)
    save_eq(ART / "d4.png", [
        r"$I_{D4} = \mathrm{sign}(I)\; |I|^{\,\beta} \qquad \beta = 0.25$",
        "Then one picture is chosen:",
        r"$0.35\;\mathrm{SNR} + 0.35\;\mathrm{SCR} + 0.20\;\mathrm{contrast} + 0.10\;(1 - \mathrm{time})$",
    ], fontsize=30)
    save_eq(ART / "score.png", [
        r"$\mathrm{tumour\ score} = 0.55\, e^{-d/2.5} + 0.15\,\mathrm{ring} + 0.15\,\mathrm{size} + 0.15\,\mathrm{SCR}$",
        r"$\mathrm{average} = 0.70 \times \mathrm{tumour\ score} + 0.30 \times \mathrm{healthy\ score}$",
    ], fontsize=28)
    save_eq(ART / "sub.png", [
        r"$S_{\mathrm{cal}} = S - S_{\mathrm{empty}}$",
        r"$S_{\mathrm{rot}} = S_{\mathrm{cal}} - \mathrm{mean\ over\ antennas}$",
        r"$S_{\mathrm{follow}} = S_{\mathrm{cal}} - \mathrm{mean\ of\ earlier\ healthy\ scans}$",
    ], fontsize=32)
    save_eq(ART / "window.png", [
        r"$0.71\ \mathrm{ns} \leq t \leq 5.71\ \mathrm{ns}$",
    ], fontsize=40)
    save_eq(ART / "cut.png", [
        r"$p = \dfrac{1}{1 + e^{-(b_0 + \sum b_j z_j)}}$",
        r"$\mathrm{call\ tumour\ when\ } p \geq t,\ \ t = \mathrm{argmax}\,(TPR - FPR)$",
    ], fontsize=32)
    save_eq(ART / "gate.png", [
        r"$\mathrm{YES\ when\ checklist\ confidence\ is\ at\ least\ } 0.45$",
    ], fontsize=36)
    save_eq(ART / "forest_call.png", [
        r"$\mathrm{score} = (\mathrm{trees\ voting\ tumour}) / 400$",
        r"$\mathrm{call\ tumour\ when\ the\ score\ reaches\ } 0.51$",
    ], fontsize=34)
    save_eq(ART / "follow_call.png", [
        r"$p = \dfrac{1}{1 + e^{-(b_0 + \sum b_j z_j)}}$",
        r"$\mathrm{call\ tumour\ when\ the\ probability\ reaches\ } 0.66$",
    ], fontsize=34)
    save_eq(ART / "rank.png", [
        r"$\mathrm{ranking} = 100 \times P(\mathrm{a\ tumour\ scan\ scores\ above\ a\ healthy\ scan})$",
    ], fontsize=32)
    save_eq(ART / "calls.png", [
        r"$\mathrm{forest\ score} = (\mathrm{trees\ voting\ tumour}) / 400$",
        r"$\mathrm{call\ tumour\ when\ that\ score\ reaches\ } 0.51$",
        r"$p = \dfrac{1}{1 + e^{-(b_0 + \sum b_j z_j)}}$",
        r"$\mathrm{call\ tumour\ when\ } p \mathrm{\ reaches\ } 0.66$",
    ], fontsize=32)
    save_curve(ART / "das_curve.png", summary["das_rows"], summary["das_gamma"],
               "DAS dimming  —  every value from 0 to 1",
               [(0.0, "textbook  0"), (0.80, "healthy scan flagged")])
    save_curve(ART / "pair_curve.png", summary["pair_rows"], summary["pair"],
               "DMAS pair squeeze  —  every value from 0 to 1",
               [(0.50, "textbook  0.50")])
    save_curve(ART / "gamma_curve.png", summary["gamma_rows"], summary["dmas_gamma"],
               "DMAS dimming  —  every value from 0 to 1",
               [(1.0, "fully dimmed")])
    save_curve(ART / "d4_curve.png", summary["d4_rows"], summary["d4"],
               "D4 compression  —  every value from 0 to 1",
               [(0.0, "no compression"), (0.85, "healthy scan flagged")])


def _fit(max_w, max_h, aspect):
    width, height = max_w, max_w / aspect
    if height > max_h:
        height = max_h
        width = height * aspect
    return width, height


def hero_then_words(prs, kicker, title, image, words, size=24, compact=False):
    """Picture as large as the slide allows. Words sit beside a tall picture, under a wide one."""
    slide = new_slide(prs)
    body_top = header(slide, kicker, title, compact=compact)
    im = PILImage.open(image)
    aspect = im.width / im.height
    floor = int(11.02 * IN) if compact else BOTTOM
    body_h = floor - body_top
    gap = int(0.22 * IN)
    side_col = int(6.2 * IN)

    # Spoken bullets wrap to two lines. Reserve enough of the slide that the last line is not cut off.
    cap = int(min(3.6, 1.15 * max(len(words), 1)) * IN)
    stack_w, stack_h = _fit(WIDTH, body_h - cap - gap, aspect)
    side_w, side_h = _fit(WIDTH - side_col - gap, body_h, aspect)
    if side_w * side_h > stack_w * stack_h * 1.12 and side_col >= int(5.4 * IN):
        picture_bottom = place(slide, image, LEFT, body_top, side_w, side_h)
        box = Box(slide, LEFT + int(side_w) + gap, body_top, WIDTH - int(side_w) - gap, body_h)
        for item in words:
            box.add(item, size=max(20, size - 2), bullet=True, after=16, leading=int(size + 8))
        # If the picture is shorter than the column, that is the aspect ratio, not a reserved gap.
        _ = picture_bottom
    else:
        bottom = place(slide, image, LEFT, body_top, WIDTH, body_h - cap - gap)
        prose(slide, words, top=bottom + gap, size=size, height=floor - bottom - gap)
    return slide


def formula_slide(prs, kicker, title, image, words, size=26):
    size = max(size, 26)
    slide = new_slide(prs)
    header(slide, kicker, title)
    # Keep the formula to a band. The explanation is the larger part of the slide.
    img_max = int(2.35 * IN)
    bottom = place(slide, image, LEFT, BODY, WIDTH, img_max)
    prose(slide, words, top=bottom + int(0.16 * IN), size=size, height=BOTTOM - bottom - int(0.2 * IN))
    return slide


def chart_slide(prs, kicker, title, image, words):
    slide = new_slide(prs)
    header(slide, kicker, title)
    prose_h = int(3.15 * IN)
    bottom = place(slide, image, LEFT, BODY, WIDTH, BOTTOM - BODY - prose_h)
    prose(slide, words, top=bottom + int(0.1 * IN), size=26, height=BOTTOM - bottom - int(0.12 * IN))
    return slide


def thank_you(prs):
    slide = new_slide(prs)
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(int(0.9 * IN)), Emu(int(4.7 * IN)), Emu(int(3.6 * IN)), Emu(22000))
    rule.fill.solid()
    rule.fill.fore_color.rgb = GOLD
    rule.line.fill.background()
    box = Box(slide, int(0.9 * IN), int(2.5 * IN), int(16 * IN), int(1.8 * IN))
    box.add("Thank you", size=72, bullet=False, bold=True, color=WHITE, after=0, leading=80)
    sub = Box(slide, int(0.9 * IN), int(5.0 * IN), int(16 * IN), int(0.7 * IN))
    sub.add("BreaWave     ·     Second review", size=28, bullet=False, color=GOLD, after=0, leading=34)
    note = Box(slide, int(0.9 * IN), int(6.0 * IN), int(16 * IN), int(2.2 * IN))
    note.add("Working on the documentation and the journal paper.", size=26, bullet=False, color=WHITE, after=0, leading=36)


def build():
    extract_media()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    make_art(summary)
    shutil.copyfile(SRC, DST)
    prs = Presentation(str(DST))
    retitle(prs)
    for i in range(len(prs.slides) - 1, 0, -1):
        delete_slide(prs, i)

    slide = new_slide(prs)
    header(slide, "01    —    INTRODUCTION", "Introduction")
    intro = Box(slide, LEFT, BODY, WIDTH, int(8.6 * IN))
    intro.add(
        "Breast cancer remains one of the most common cancers among women, and finding it early improves survival. X-ray mammography and MRI are the clinical standard, but they are ionizing, expensive, and not ideal for frequent screening.",
        size=26, bullet=False, after=20, leading=36,
    )
    intro.add(
        "Microwave imaging is a safe, non-ionizing alternative. It uses the difference in how healthy tissue and a tumour slow the wave. Most published work still tests one image-building method on its own, with no single path from the raw scan to a decision.",
        size=26, bullet=False, after=20, leading=36,
    )
    intro.add(
        "BreaWave is that path. A raw scan is read, cleaned when it needs cleaning, and turned into a picture by DAS, DMAS and DMAS-D4. The clearest picture is kept, and the bright region in it is rebuilt at higher detail. This review adds tumour detection on that picture. The documentation and the journal paper are still being written.",
        size=26, bullet=False, after=0, leading=36,
    )

    hero_then_words(
        prs, "02    —    FLOWCHART", "The pipeline, up to tumour detection",
        ART / "flow.png",
        ["Steps 1 to 7 were already in place. This review explains the two picture settings the scans moved, and adds step 8. Documentation and the journal paper are still in progress."],
        size=22, compact=True,
    )

    slide = new_slide(prs)
    header(slide, "03    —    WORK ALREADY IN PLACE", "What was already built")
    prose(slide, [
        "A scan arrives as a Touchstone **.s2p** or a UM-BMID **.mat**. The extension picks the reader, and a broken number stops the run.",
        "A raw Touchstone file keeps only the signal that crossed the breast, repairs spikes, and smooths the trace. A UM-BMID scan is already clean, so it is left as it arrived.",
        "The frequencies become the echo over time. **DAS**, **DMAS** and **DMAS-D4** each build a picture from the same delays, and one of the three is chosen. The brightest region is then rebuilt from the original traces, on a denser grid.",
    ], size=24, height=int(2.95 * IN))
    bottom = place_pair(
        slide, MEDIA / "image13.jpeg", MEDIA / "image16.png",
        BODY + int(3.05 * IN), WIDTH, int(4.7 * IN),
    )
    prose(slide, [
        "Left: one scan, three pictures. DMAS-D4 scored highest and was kept. Right: another scan, where DAS was kept. The green cross is the labelled tumour. The box is the bright spot found with no label.",
    ], top=bottom + int(0.08 * IN), size=22, height=BOTTOM - bottom - int(0.1 * IN))

    formula_slide(
        prs, "04    —    SETTINGS THE SCANS MOVED", "Two settings, and where each one is used",
        ART / "constants.png",
        [
            "**γ** multiplies the agreement factor on a **DAS** picture, after the delayed echoes are added. It is used nowhere else. The textbook leaves it at **0**, so the antenna ring still runs the picture. The scans keep **0.55**.",
            "**α** is the power on each antenna-pair product inside **DMAS**. DMAS-D4 is built from that same picture, so this one number is used twice. The textbook square root is **0.50**. The scans keep **0.30**.",
            "Both were tried from **0 to 1**, step 0.05, on **12 scans**. The spot was picked without the tumour label. The label was used only afterwards, to measure the miss.",
        ],
    )

    chart_slide(prs, "05    —    DAS DIMMING", "DAS γ  —  why 0.55, not zero", ART / "das_curve.png", [
        "**0**, the textbook, scores **57** and the spot sits **5.3 cm** off. The antenna ring is still in charge.",
        "**0.55** scores **64** and the miss is **3.4 cm**. The three healthy scans stay clear. That is the top of the curve, so it is the default.",
        "Past **0.80** one of the three healthy scans is called a tumour. We do not go past the top.",
    ])

    chart_slide(prs, "06    —    PAIR SQUEEZE", "DMAS α  —  why 0.30, not the square root", ART / "pair_curve.png", [
        "The textbook square root, **0.50**, scores **59** and lands **3.6 cm** away.",
        "**0.30** scores **62** and lands **3.2 cm** away. One α has to feed both DMAS and DMAS-D4. 0.30 is that shared value.",
    ])

    slide = new_slide(prs)
    header(slide, "07    —    THE MODULE", "What tumour detection decides")
    prose(slide, [
        "This module answers one question: does this scan contain a tumour, or is it healthy tissue?",
        "It does not read the lab label to decide. The label is used to teach the model, and afterwards to check whether the call was right. The BI-RADS field in these files is breast density, not a cancer grade.",
        "A first visit and a follow-up are different problems. A first visit has a single measurement. A follow-up can remove an earlier healthy scan of the same breast, taken in the same sitting. Each one therefore has its own model.",
        "The scores are research rankings on manufactured breast phantoms. They are not a diagnosis, and they are not a benign-versus-malignant result.",
    ], size=26)

    slide = new_slide(prs)
    header(slide, "08    —    THE DATA", "What we were given, and why the pictures are generation 3")
    bottom = add_table(
        slide,
        ["Generation", "What it is", "First scan", "Follow-up", "Inside the score"],
        [
            ["1", "Older phantoms. The bright spot is a poor guide to the labelled tumour.", "66 scans", "46 scans", "67, then 86"],
            ["2", "Tumour and healthy were not mixed inside one sitting.", "2 scans", "Left out", "Too few, and unsafe to follow"],
            ["3", "Newest. Healthy scans share the session with the tumour scans.", "200 scans", "200 scans", "72, then 99"],
        ],
        [int(2.1 * IN), int(7.4 * IN), int(2.2 * IN), int(2.2 * IN), int(5.0 * IN)],
        top=BODY,
        font=18,
        highlight={3},
        row_height=int(1.4 * IN),
    )
    prose(slide, [
        "A phantom is a manufactured breast, not a patient. Each scan is the reflection at the transmitting antenna, at **1,001** frequencies from **1 to 8 GHz**. The empty chamber is stored with the scan and is subtracted first.",
        "The pictures later are generation 3, phantom **A14F1**, because that sitting has a labelled **3 cm** tumour and a healthy scan of the same breast, and generation 3 is **200** of the **268** first-scan test scans. The headline **71** is not generation 3 alone. It is all **268** scans, from **27** phantoms, half and half. The follow-up is **246** scans from **24** phantoms. Generation 2 is left out of the follow-up, because the sitting itself would give the answer.",
    ], top=bottom + int(0.14 * IN), size=20, height=BOTTOM - bottom - int(0.12 * IN))

    formula_slide(
        prs, "09    —    HOW A TUMOUR SHOWS", "The shared ring is removed. What is left is the clue.",
        ART / "sub.png",
        [
            "Skin and the antenna ring look almost the same from every antenna. A tumour does not. The empty chamber comes off first. Then the part that is the same at every antenna comes off. Echoes before **0.71 ns** are the antenna. Echoes after **5.71 ns** are past the breast.",
            "Those echoes are added back with delay-and-sum on a **12 cm by 12 cm** map. The bright centre is tissue every antenna sees. It is on the tumour scan and on the healthy scan. Brightness alone is not the tumour.",
            "A follow-up subtracts earlier healthy scans of that phantom, same sitting, the **same number** for a tumour scan and a healthy scan, and never more than three. The count itself cannot be the clue.",
        ],
    )

    slide = new_slide(prs)
    header(slide, "10    —    MODELS AND THRESHOLDS", "Two learned models, and one fixed checklist")
    bottom = add_table(
        slide,
        ["Call", "Algorithm", "Threshold", "What it means"],
        [
            ["Picture checklist", "Fixed formula. Not trained.", "0.45", "YES on the picture. This draws the boxes. Ranking 50."],
            ["First scan", "Random forest. 400 decision trees.", "0.51 saved. 0.50 is only the untuned count.", "Share of trees that vote tumour. Ranking 71."],
            ["Follow-up", "Logistic regression.", "0.66 saved. 0.50 is only the round count.", "Probability from the weighted signal. Ranking 97."],
        ],
        [int(3.2 * IN), int(4.6 * IN), int(5.2 * IN), int(5.9 * IN)],
        top=BODY,
        font=18,
        highlight={2, 3},
        row_height=int(1.45 * IN),
    )
    prose(slide, [
        "The forest reads summaries of the signal and of the picture together. A leaf must hold at least **3** scans, and the two classes are given equal weight. A score of **0.51** means at least **204** of the 400 trees vote tumour. Logistic regression reads only the signal after the shared ring is removed. It does not need the picture. Each number is scaled on the practice breasts, and a penalty keeps the weights from becoming extreme.",
    ], top=bottom + int(0.16 * IN), size=20, height=BOTTOM - bottom - int(0.12 * IN))

    formula_slide(
        prs, "11    —    THE FORMULAS", "How a score becomes a yes or a no",
        ART / "calls.png",
        [
            "The checklist says YES when its confidence reaches **0.45**. On the **268** scans of the first-scan test it said YES on all **134** tumours and all **134** healthy scans, so it ranks at **50**. Its confidence is one input to the forest. It is not the forest’s answer.",
            "The **71** and the **97** are ranking scores: the chance that a tumour scan scores above a healthy scan. A cut only draws the yes-or-no line. It does not change that ranking. **0.50** is the round line used to count hits before tuning. **0.51** and **0.66** are the cuts stored with the saved models, chosen on practice breasts only.",
        ],
    )

    slide = new_slide(prs)
    header(slide, "12    —    TRAINING AND TESTING", "A breast is never on both sides")
    prose(slide, [
        "There are **27** phantoms in the first-scan test and **24** in the follow-up. A random split of scans would put the same phantom on both sides, and the model would memorise that breast’s skin and antenna pattern. The split is by phantom name.",
        "The fair scans are divided into **5** groups. One group is locked away. On the other phantoms, a **4**-group test chooses the summaries, forest or logistic, whether extra scans may be used in training, and the yes-or-no cut. The hidden breasts never vote on that choice. The winner is scored once on the locked group. The whole split is repeated **3** times.",
        "The first-scan **71** moves by about **2** points across those repeats. The follow-up **97** moves by a fraction of a point.",
        "A check that sees only antenna radius, session number and generation, with none of the microwave signal, scores about **47** on a first scan and about **49** on a follow-up. The day and the hardware are not the answer.",
        "After that measurement, one forest was saved for a new scan. It was fit on **1,457** scans, the fair scans plus the other scans of the practice phantoms. The follow-up model uses the fair scans only, **246**. Scoring a saved model on the scans it was fit on is not the reported result.",
    ], size=24)

    slide = new_slide(prs)
    header(slide, "13    —    THE METRICS", "Ranking, and the yes-or-no line")
    bottom = place(slide, ART / "rank.png", LEFT, BODY, WIDTH, int(1.35 * IN))
    bottom = add_table(
        slide,
        ["Result", "Ranking", "Found", "Cleared", "How to read it"],
        [
            ["Picture checklist, gate 0.45", "50", "100%", "0%", "Tumour every time. 134 false alarms of 134."],
            ["Setup only, no signal", "47", "47%", "49%", "Day and hardware. The leak check."],
            ["First scan, round cut 0.50", "71", "74%", "57%", "About 99 caught, 35 missed, 58 false, 76 cleared."],
            ["First scan, practice cut ~0.52", "71", "66%", "65%", "Same ranking. The saved cut is 0.51."],
            ["Follow-up, round cut 0.50", "97", "90%", "92%", "About 110 caught, 13 missed, 10 false, 113 cleared."],
            ["Follow-up, practice cut 0.66", "97", "88%", "95%", "Same ranking. Fewer false alarms."],
        ],
        [int(4.8 * IN), int(1.7 * IN), int(1.6 * IN), int(1.7 * IN), int(9.1 * IN)],
        top=bottom + int(0.12 * IN),
        font=16,
        highlight={3, 6},
        row_height=int(0.95 * IN),
    )
    prose(slide, [
        "Found is tumours called tumour. Cleared is healthy scans left alone. Generation 3 alone is **72** on a first scan and **99** on a follow-up. Generation 1 is **67** and **86**. Tumours of **2 cm** and under still rank at about **97** on a follow-up. The follow-up is higher because that sitting’s healthy breast has been taken out.",
    ], top=bottom + int(0.1 * IN), size=18, height=BOTTOM - bottom - int(0.08 * IN))

    hero_then_words(
        prs, "14    —    RESULT  ·  THE SCORES", "Checklist 50, first scan 71, follow-up 97",
        SLIDES / "01_detection_scores.png",
        [
            "The left bar was not trained. It is the picture checklist, and it scores **50**. The middle bar is the first-scan forest, **71**. The right bar is the follow-up, **97**.",
            "The dashed line is a coin toss. These are rankings on held-out phantoms, not the accuracy of one picture, and not a diagnosis.",
        ],
        size=22, compact=True,
    )

    hero_then_words(
        prs, "15    —    RESULT  ·  WHY THE BOXES SCORE 50", "Same phantom, tumour and healthy",
        SLIDES / "02_gen3_tumour_and_healthy.png",
        [
            "Generation 3, phantom **A14F1**. Left is a labelled **3 cm** tumour. Right is a healthy scan of that breast. Empty chamber off, shared ring off, then a 1 to 4 GHz image.",
            "The bright centre is on both. The cyan box says YES on both, at **0.83** and **0.84**. The green cross is the lab tumour. The white dot is the brightest point. The box does not use the cross, and it does not sit on it.",
        ],
        size=20, compact=True,
    )

    hero_then_words(
        prs, "16    —    RESULT  ·  THE WINDOW", "First scan of A14F1",
        SLIDES / "gui_first_scan.png",
        [
            "The real window after Run. The blue bar is the study score for a first scan, **71**, with the follow-up **97** beside it. That bar is not this one picture.",
            "The green YES line is the checklist on this image: confidence **1.00** against the **0.45** gate, spot about **1.1 cm**. The boxes miss the green cross. The bright centre is shared tissue.",
        ],
        size=20, compact=True,
    )

    hero_then_words(
        prs, "17    —    RESULT  ·  THE WINDOW", "Follow-up of A14F1",
        SLIDES / "gui_followup.png",
        [
            "The same window after the healthy scan from that sitting was subtracted. The blue bar now marks follow-up, **97**. The bright centre has broken up, because the shared breast is gone.",
            "The YES line is still the checklist, not the logistic model: confidence **1.00**, overall **0.77**, spot about **2.3 cm**. The **97** is the ranking across **24** held-out phantoms, not the number on this screen.",
        ],
        size=20, compact=True,
    )

    slide = new_slide(prs)
    header(slide, "18    —    TO CLOSE", "What to leave the room with")
    prose(slide, [
        "The data are phantom scans. The pictures are generation 3, and the score still includes the older generations.",
        "The boxes on the screen are a fixed checklist with a gate at **0.45**. It scores **50**, because it says tumour on healthy scans too.",
        "The trained results are a random forest of **400** trees, cut **0.51**, scoring **71** on a first scan of a hidden breast, and logistic regression, cut **0.66**, scoring **97** when an earlier healthy scan of that breast can be removed.",
    ], size=28)

    slide = new_slide(prs)
    header(slide, "19    —    RESULTS", "Results")
    prose(slide, [
        "Both file types, Touchstone and MATLAB, load and read correctly, and a broken reading stops the run.",
        "Signal cleaning keeps the real shape of a raw Touchstone file. A UM-BMID scan is left as it arrived.",
        "DAS, DMAS and DMAS-D4 each build a picture, and one of the three is chosen.",
        "The brightest region is found and scored, then rebuilt from the original traces on a denser grid.",
        "The two picture settings the scans moved are DAS dimming **0.55** and pair squeeze **0.30**.",
        "Tumour detection scores **71** on a first scan and **97** on a follow-up. The old image rule, on the same test, scores **50**.",
        "Documentation and journal publication are work in progress.",
    ], size=26)

    slide = new_slide(prs)
    header(slide, "20    —    REFERENCES", "References")
    refs = Box(slide, LEFT, BODY, WIDTH, int(8.6 * IN))
    for item in [
        '[1] T. Reimer and S. Pistorius, "The Diagnostic Performance of Machine Learning in Breast Microwave Sensing on an Experimental Dataset," IEEE Journal of Electromagnetics, RF, and Microwaves in Medicine and Biology, vol. 6, no. 1, pp. 139-145, 2022.',
        '[2] T. Reimer, J. Krenkevich, and S. Pistorius, "An Open-Access Experimental Dataset for Breast Microwave Imaging," Proc. 14th European Conference on Antennas and Propagation, Copenhagen, 2020.',
        '[3] S. A. Shah Karam, D. O\'Loughlin, and B. Mohammadzadeh Asl, "A Novel Sophisticated Form of DMAS Beamformer: Application to Breast Cancer Detection," Biomedical Signal Processing and Control, vol. 74, art. no. 103516, 2022.',
        '[4] T. Reimer and S. Pistorius, "Review and Analysis of Tumour Detection and Image Quality Analysis in Experimental Breast Microwave Sensing," Sensors, vol. 23, no. 11, art. no. 5123, 2023.',
    ]:
        refs.add(item, size=24, bullet=False, after=22, leading=36)

    hero_then_words(
        prs, "21    —    TIMELINE", "Timeline",
        ART / "gantt.png",
        ["Work through the second week of October is done. The third week, documentation and the journal paper, is in progress. The fourth week is still planned."],
        size=24, compact=True,
    )

    thank_you(prs)
    prs.save(str(DST))
    print(f"saved {DST} slides={len(prs.slides)}")


if __name__ == "__main__":
    build()

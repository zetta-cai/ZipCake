#!/usr/bin/env python3
"""
Generate publication-grade, 100% editable native PowerPoint (.pptx) academic
systems architecture and evaluation diagrams for ZipCake, and export tight
vector PDFs via LibreOffice Impress (`soffice --headless --convert-to pdf`).

Aesthetic standard: USENIX FAST / OSDI / SOSP style.
- Pure white canvas (#FFFFFF), sharp orthogonal containers, dashed subsystem
  boundaries, zero rounded rainbow pills, zero dark title headers, zero Vx tags.
- Minimum readable typography (>= 7.0 pt across labels), zero arrow-over-text
  crossings, restrained 3-accent palette + grayscale/charcoal linework.
"""

import json
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
METRICS_PATH = os.path.join(os.path.dirname(SCRIPT_DIR), "data", "verified_metrics.json")

# Restrained USENIX / ACM Academic 3-Color + Neutral Grayscale Palette
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x18, 0x18, 0x1B)       # Primary ink / borders
CHARCOAL = RGBColor(0x37, 0x41, 0x51)    # Secondary ink
MUTED = RGBColor(0x6B, 0x72, 0x80)       # Dashed boundaries / axis ticks
BG_SUBTLE = RGBColor(0xF8, 0xF9, 0xFA)   # Light architectural zone wash
BG_GRAY = RGBColor(0xE5, 0xE7, 0xEB)     # Idle / baseline bar fill
LINE_GRAY = RGBColor(0xD1, 0xD5, 0xDB)   # Subtle gridlines / dividers

# Accent 1: Steel Blue (Dense Mainstream Path / 4b-BP4)
BLUE_INK = RGBColor(0x23, 0x4E, 0x70)
BLUE_TINT = RGBColor(0xEE, 0xF4, 0xF9)
BLUE_BAR = RGBColor(0x4A, 0x7C, 0xA5)

# Accent 2: Muted Terracotta (Outliers / Sparse OOB Residual Path / IE Divergence)
TERRA_INK = RGBColor(0xB4, 0x4B, 0x29)
TERRA_TINT = RGBColor(0xFC, 0xF1, 0xEC)
TERRA_BAR = RGBColor(0xCC, 0x6B, 0x49)

# Accent 3: Sage Green (ZipCake / Decoupled Execution / Latency & Occupancy Win)
SAGE_INK = RGBColor(0x27, 0x67, 0x49)
SAGE_TINT = RGBColor(0xEC, 0xF6, 0xF0)
SAGE_BAR = RGBColor(0x38, 0x8E, 0x66)

# Accent 4 (Chart distinction only): Ochre / Slate
OCHRE_INK = RGBColor(0x9A, 0x67, 0x00)
AMBER_BAR = RGBColor(0xD9, 0x77, 0x06)
SLATE_BAR = RGBColor(0x7C, 0x87, 0x98)

FONT_SANS = "Liberation Sans"


def new_prs(width_in: float, height_in: float) -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(width_in)
    prs.slide_height = Inches(height_in)
    return prs


def clear_effects(shape):
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for child in list(spPr):
        if child.tag.endswith("effectLst"):
            spPr.remove(child)
    spPr.append(parse_xml('<a:effectLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'))
    style = shape._element.find(qn("p:style"))
    if style is not None:
        eff = style.find(qn("a:effectRef"))
        if eff is not None:
            eff.set("idx", "0")


def set_dash(shape, dash="dash"):
    ln = shape._element.spPr.find(qn("a:ln"))
    if ln is None:
        return
    for child in list(ln):
        if child.tag.endswith("prstDash"):
            ln.remove(child)
    ln.append(parse_xml(f'<a:prstDash xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" val="{dash}"/>'))


def add_rect(
    slide, x, y, w, h, text="", fill=WHITE, border=BLACK, border_pt=1.0,
    font_size=8.5, bold=False, color=BLACK, align=PP_ALIGN.CENTER,
    valign=MSO_ANCHOR.MIDDLE, margin_lr=0.04, margin_tb=0.02,
    dash=None, line_spacing=1.06,
):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
        if dash:
            set_dash(shp, dash)
    clear_effects(shp)

    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)

    if text:
        lines = text.split("\n")
        for idx, line in enumerate(lines):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            p.space_before = Pt(0)
            p.space_after = Pt(1.0 if idx < len(lines) - 1 else 0)
            r = p.add_run()
            r.text = line
            r.font.name = FONT_SANS
            r.font.size = Pt(font_size)
            r.font.bold = bold
            r.font.color.rgb = color
    return shp


def add_label(
    slide, x, y, w, h, text, font_size=8.5, bold=False, color=BLACK,
    align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, fill=None,
):
    return add_rect(
        slide, x, y, w, h, text=text, fill=fill, border=None,
        font_size=font_size, bold=bold, color=color, align=align,
        valign=valign, margin_lr=0.01, margin_tb=0.0,
    )


def add_step_badge(slide, x, y, num_str, accent=BLACK, size=0.18):
    return add_rect(
        slide, x, y, size, size, num_str, fill=accent, border=accent, border_pt=0.7,
        font_size=7.2, bold=True, color=WHITE, margin_lr=0.0, margin_tb=0.0,
    )


def add_arrow(slide, x1, y1, x2, y2, color=BLACK, width_pt=1.2, dash=None, arrow_end=True, arrow_start=False):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    clear_effects(conn)
    ln = conn._element.spPr.find(qn("a:ln"))
    if ln is not None:
        if dash:
            ln.append(parse_xml(f'<a:prstDash xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" val="{dash}"/>'))
        if arrow_start:
            ln.append(parse_xml('<a:headEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
        if arrow_end:
            ln.append(parse_xml('<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
    return conn


def add_line(slide, x1, y1, x2, y2, color=LINE_GRAY, width_pt=0.9, dash=None):
    return add_arrow(slide, x1, y1, x2, y2, color=color, width_pt=width_pt, dash=dash, arrow_end=False, arrow_start=False)


def add_ortho_arrow(slide, pts, color=BLACK, width_pt=1.2, dash=None, arrow_end=True):
    """Draw orthogonal polyline through `pts` = [(x0,y0), ...] with clean terminal arrowhead."""
    for idx in range(len(pts) - 1):
        x1, y1 = pts[idx]
        x2, y2 = pts[idx + 1]
        is_last = (idx == len(pts) - 2)
        add_arrow(slide, x1, y1, x2, y2, color=color, width_pt=width_pt,
                  dash=dash, arrow_end=(arrow_end and is_last), arrow_start=False)


def add_oval(slide, cx, cy, rx, ry, text="", fill=WHITE, border=BLACK, border_pt=1.0, font_size=7.5, bold=True, color=BLACK):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - rx), Inches(cy - ry), Inches(2 * rx), Inches(2 * ry))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = border
    shp.line.width = Pt(border_pt)
    clear_effects(shp)
    if text:
        tf = shp.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = text
        r.font.name = FONT_SANS
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.color.rgb = color
    return shp


def draw_hbm_icon(slide, x, y, w, h):
    """Stacked 3D silicon DRAM stack icon representing Off-Chip HBM."""
    n_slices = 4
    pin_h = 0.05
    stack_h = h - pin_h
    slice_h = (stack_h - (n_slices - 1) * 0.02) / n_slices
    for i in range(n_slices):
        sy = y + i * (slice_h + 0.02)
        add_rect(slide, x + 0.02, sy, w - 0.04, slice_h, "",
                 fill=BLUE_TINT if i == 0 else WHITE,
                 border=BLACK, border_pt=0.85, margin_lr=0.0, margin_tb=0.0)
    for frac in (0.28, 0.50, 0.72):
        px = x + w * frac
        add_line(slide, px, y + stack_h, px, y + h, color=BLACK, width_pt=0.95)


def draw_cta_slots_bar(slide, x, y, w, h, active_ctas, max_slots=5, active_fill=SAGE_BAR, active_border=SAGE_INK):
    """SM capacity bar showing concrete CTA block icons inside a 48 KB SM frame."""
    add_rect(slide, x, y, w, h, "", fill=WHITE, border=BLACK, border_pt=0.9)
    pad = 0.04
    gap = 0.04
    slot_w = (w - 2 * pad - (max_slots - 1) * gap) / max_slots
    sh = h - 2 * pad
    for i in range(max_slots):
        sx = x + pad + i * (slot_w + gap)
        is_act = (i < active_ctas)
        add_rect(slide, sx, y + pad, slot_w, sh, f"CTA{i}" if is_act else "Idle",
                 fill=active_fill if is_act else BG_GRAY,
                 border=active_border if is_act else MUTED,
                 border_pt=0.8, font_size=7.0, bold=is_act,
                 color=WHITE if is_act else MUTED,
                 dash=None if is_act else "dash", margin_lr=0.0, margin_tb=0.0)


def draw_matrix_grid(
    slide, x, y, w, h, rows, cols, fill=WHITE, border=BLUE_INK,
    grid_color=LINE_GRAY, highlight_cols=None, highlight_rows=None,
    highlight_fill=BLUE_TINT, sparse_dots=None, dot_fill=TERRA_BAR,
    hollow_dots=False, label="", label_fill=None, top_dim="", left_dim="",
    label_font=7.2, label_color=BLACK, border_pt=1.0,
):
    """Draw a visual 2D matrix grid with cell subdivisions, optional lane highlights, and sparse markers."""
    add_rect(slide, x, y, w, h, "", fill=fill, border=border, border_pt=border_pt)
    cw = w / cols
    ch = h / rows

    if highlight_rows:
        for r in highlight_rows:
            if 0 <= r < rows:
                add_rect(slide, x, y + r * ch, w, ch, "", fill=highlight_fill, border=None)
    if highlight_cols:
        for c in highlight_cols:
            if 0 <= c < cols:
                add_rect(slide, x + c * cw, y, cw, h, "", fill=highlight_fill, border=None)

    for c in range(1, cols):
        add_line(slide, x + c * cw, y, x + c * cw, y + h, color=grid_color, width_pt=0.45)
    for r in range(1, rows):
        add_line(slide, x, y + r * ch, x + w, y + r * ch, color=grid_color, width_pt=0.45)

    add_rect(slide, x, y, w, h, "", fill=None, border=border, border_pt=border_pt)

    if sparse_dots:
        rx = min(cw, ch) * 0.30
        for (dr, dc) in sparse_dots:
            if 0 <= dr < rows and 0 <= dc < cols:
                if hollow_dots:
                    add_oval(slide, x + (dc + 0.5) * cw, y + (dr + 0.5) * ch, rx, rx, "",
                             fill=WHITE, border=dot_fill, border_pt=0.95)
                else:
                    add_rect(slide, x + dc * cw + 0.012, y + dr * ch + 0.012, cw - 0.024, ch - 0.024, "",
                             fill=dot_fill, border=dot_fill, border_pt=0.5)

    if label:
        if label_fill is not None:
            lw = min(w - 0.08, max(0.45, len(label) * 0.068))
            lh = min(h - 0.06, 0.24)
            add_rect(slide, x + (w - lw) * 0.5, y + (h - lh) * 0.5, lw, lh, label,
                     fill=label_fill, border=border, border_pt=0.55,
                     font_size=label_font, bold=True, color=label_color, margin_lr=0.02, margin_tb=0.0)
        else:
            add_label(slide, x, y, w, h, label, font_size=label_font, bold=True, color=label_color, align=PP_ALIGN.CENTER)
    if top_dim:
        add_label(slide, x - 0.08, y - 0.17, w + 0.16, 0.16, top_dim, font_size=7.0, bold=True, color=CHARCOAL, align=PP_ALIGN.CENTER)
    if left_dim:
        add_label(slide, x - 0.24, y, 0.22, h, left_dim, font_size=7.0, bold=True, color=CHARCOAL, align=PP_ALIGN.RIGHT)


def draw_op_circle(slide, cx, cy, r, sym, fill=WHITE, border=BLACK, font_size=8.2, color=BLACK):
    return add_oval(slide, cx, cy, r, r, sym, fill=fill, border=border, border_pt=0.95, font_size=font_size, bold=True, color=color)


def draw_bitmap_strip(slide, x, y, w, h, active_indices, total=32, active_fill=SAGE_BAR, active_border=SAGE_INK):
    add_rect(slide, x, y, w, h, "", fill=WHITE, border=BLACK, border_pt=0.8)
    cw = w / total
    act_set = set(active_indices)
    for i in range(total):
        if i in act_set:
            add_rect(slide, x + i * cw, y, cw, h, "", fill=active_fill, border=active_border, border_pt=0.4)
        elif i > 0:
            add_line(slide, x + i * cw, y, x + i * cw, y + h, color=LINE_GRAY, width_pt=0.35)
    add_rect(slide, x, y, w, h, "", fill=None, border=BLACK, border_pt=0.8)


def draw_packet_strip(slide, x, y, w, h, n_blocks=5, fill=TERRA_TINT, border=TERRA_INK, text="4B"):
    gap = 0.025
    bw = (w - (n_blocks - 1) * gap) / n_blocks
    for i in range(n_blocks):
        bx = x + i * (bw + gap)
        add_rect(slide, bx, y, bw, h, text if i == 0 else "", fill=fill, border=border,
                 border_pt=0.8, font_size=6.8, bold=True, color=border, margin_lr=0.0, margin_tb=0.0)


# ---------------------------------------------------------------------------
# Figure 1: Three-Paradigm Visual Hardware Comparison
# (a) Two-Pass Lossless (Extra HBM Round-Trip)
# (b) Inline-Escape 3-Bit (The 3-Bit SIMT Wall: 81.8% Row Divergence)
# (c) ZipCake: Algebraic Decoupling (Lockstep Phase 1 + 1-Shot OOB + 5 CTAs/SM)
# Canvas: 11.6" x 3.95"
# ---------------------------------------------------------------------------
def build_fig1_on_slide(slide):
    W, H = 11.6, 3.95
    add_rect(slide, 0, 0, W, H, "", fill=WHITE, border=None)

    add_line(slide, 3.62, 0.10, 3.62, H - 0.10, color=MUTED, width_pt=0.9, dash="dash")
    add_line(slide, 7.48, 0.10, 7.48, H - 0.10, color=MUTED, width_pt=0.9, dash="dash")

    # ================= PANEL (a): Two-Pass Lossless =================
    ax, ay, aw = 0.14, 0.08, 3.36
    add_label(slide, ax, ay, aw, 0.24,
              "(a) Two-Pass Lossless (HBM Round-Trip)",
              font_size=9.5, bold=True, color=BLACK)

    # Off-Chip HBM box
    h1_y, h1_h = ay + 0.30, 0.94
    add_rect(slide, ax, h1_y, aw, h1_h, "", fill=BG_SUBTLE, border=MUTED, border_pt=0.9, dash="dash")
    draw_hbm_icon(slide, ax + 0.08, h1_y + 0.10, 0.40, 0.28)
    add_label(slide, ax + 0.04, h1_y + 0.42, 0.48, 0.18, "HBM", font_size=7.2, bold=True, color=BLACK, align=PP_ALIGN.CENTER)

    draw_matrix_grid(slide, ax + 0.60, h1_y + 0.16, 1.00, 0.48, rows=2, cols=5,
                     fill=BLUE_TINT, border=BLUE_INK, label="KV_comp\n(11.2 b/e)", label_font=7.0, label_color=BLUE_INK)
    draw_matrix_grid(slide, ax + 1.74, h1_y + 0.14, 1.50, 0.52, rows=2, cols=7,
                     fill=TERRA_TINT, border=TERRA_INK, label="Temp BF16 K,V\n(16 b/e = 4 KB/tile)",
                     label_font=7.0, label_color=TERRA_INK)

    # On-Chip SM box
    s1_y, s1_h = ay + 1.48, 1.88
    add_rect(slide, ax, s1_y, aw, s1_h, "", fill=WHITE, border=BLACK, border_pt=1.0)
    add_label(slide, ax + 0.10, s1_y + 0.04, 1.80, 0.18,
              "GPU SM (2 Separate Kernels)", font_size=7.3, bold=True, color=BLACK)

    add_rect(slide, ax + 0.14, s1_y + 0.30, 1.36, 0.54, "Kernel 1:\nDecompress",
             fill=BLUE_TINT, border=BLUE_INK, border_pt=0.9, font_size=7.6, bold=True, color=BLUE_INK)
    add_rect(slide, ax + 1.84, s1_y + 0.30, 1.38, 0.54, "Kernel 2:\nSDPA / FA2",
             fill=WHITE, border=BLACK, border_pt=0.9, font_size=7.6, bold=True, color=BLACK)

    # HBM Round-Trip Arrows cleanly separated from labels
    add_arrow(slide, ax + 1.00, h1_y + 0.64, ax + 0.66, s1_y + 0.30, color=BLUE_INK, width_pt=1.2)
    add_arrow(slide, ax + 1.26, s1_y + 0.30, ax + 2.02, h1_y + 0.66, color=TERRA_INK, width_pt=1.4)
    add_arrow(slide, ax + 2.86, h1_y + 0.66, ax + 2.52, s1_y + 0.30, color=TERRA_INK, width_pt=1.4)
    add_rect(slide, ax + 1.18, h1_y + 0.78, 1.86, 0.19, "Extra BF16 Write + Read",
             fill=WHITE, border=TERRA_INK, border_pt=0.6, font_size=7.0, bold=True, color=TERRA_INK, margin_lr=0.02, margin_tb=0.0)

    # Clean direct path from Kernel 2 down to Out O (BF16), bottleneck callout at bottom-left!
    add_rect(slide, ax + 0.14, s1_y + 1.10, 1.56, 0.64,
             "Bandwidth Bottleneck:\nFull BF16 Materialization",
             fill=TERRA_TINT, border=TERRA_INK, border_pt=0.8, font_size=7.2, bold=True, color=TERRA_INK)
    add_arrow(slide, ax + 2.53, s1_y + 0.84, ax + 2.53, s1_y + 1.16, color=BLACK, width_pt=1.3)
    draw_matrix_grid(slide, ax + 1.90, s1_y + 1.18, 1.30, 0.52, rows=2, cols=5,
                     fill=BG_GRAY, border=CHARCOAL, label="Out O (BF16)", label_font=7.2, label_color=BLACK)

    add_rect(slide, ax, ay + 3.46, aw, 0.36,
             "2.6x–3.0x Slower vs. SDPA  (3.88 ms)",
             fill=BG_GRAY, border=TERRA_INK, border_pt=0.9, font_size=7.8, bold=True, color=TERRA_INK)

    # ================= PANEL (b): Inline-Escape 3-Bit Wall =================
    bx, by, bw = 3.74, 0.08, 3.62
    add_label(slide, bx, by, bw, 0.24,
              "(b) Inline-Escape 3-Bit (The 3-Bit SIMT Wall)",
              font_size=9.5, bold=True, color=TERRA_INK)

    # Top: Clean 8-slot Code-Space Bar (7 Data + 1 ESC)
    hw_y, hw_h = by + 0.30, 0.68
    add_rect(slide, bx, hw_y, bw, hw_h, "", fill=BG_SUBTLE, border=TERRA_INK, border_pt=0.9)
    add_label(slide, bx + 0.08, hw_y + 0.03, bw - 0.16, 0.18,
              "Width-7 (7 Data Codes + ESC Sentinel) -> 1.32% Tail",
              font_size=7.3, bold=True, color=TERRA_INK, align=PP_ALIGN.CENTER)
    slot_w7 = (bw - 1.06) / 8.0
    yb7 = hw_y + 0.26
    for i in range(7):
        xi = bx + 0.10 + i * slot_w7
        add_rect(slide, xi, yb7, slot_w7 - 0.03, 0.32, str(i),
                 fill=BLUE_BAR, border=BLUE_INK, border_pt=0.65, font_size=7.4, bold=True, color=WHITE, margin_lr=0.0)
    ex7 = bx + 0.10 + 7 * slot_w7
    add_rect(slide, ex7, yb7, slot_w7 * 1.35, 0.32, "ESC",
             fill=TERRA_INK, border=TERRA_INK, border_pt=0.75, font_size=7.1, bold=True, color=WHITE, margin_lr=0.0)
    add_rect(slide, ex7 + slot_w7 * 1.44, yb7, 0.72, 0.32, "1.32%",
             fill=TERRA_TINT, border=TERRA_INK, border_pt=0.9, font_size=7.4, bold=True, color=TERRA_INK, margin_lr=0.0)

    # Middle: Warp SIMT Timeline with explicit 3-item legend and 10 spacious row columns
    wy2, wh2 = by + 1.06, 2.30
    add_rect(slide, bx, wy2, bw, wh2, "", fill=WHITE, border=TERRA_INK, border_pt=1.0)
    add_label(slide, bx + 0.08, wy2 + 0.04, bw - 0.16, 0.18,
              "Warp SIMT Row Loop (32 Lanes x 16 Rows): In-Loop Branching",
              font_size=7.4, bold=True, color=BLACK, align=PP_ALIGN.CENTER)

    # Inline color legend
    leg_y = wy2 + 0.24
    add_rect(slide, bx + 0.16, leg_y + 0.02, 0.12, 0.11, "", fill=BLUE_BAR, border=BLUE_INK, border_pt=0.6)
    add_label(slide, bx + 0.31, leg_y, 0.68, 0.16, "Lockstep", font_size=7.0, color=CHARCOAL)
    add_rect(slide, bx + 1.08, leg_y + 0.02, 0.12, 0.11, "", fill=TERRA_BAR, border=TERRA_INK, border_pt=0.6)
    add_label(slide, bx + 1.23, leg_y, 0.66, 0.16, "Outlier", font_size=7.0, color=TERRA_INK, bold=True)
    add_rect(slide, bx + 1.98, leg_y + 0.02, 0.12, 0.11, "", fill=BG_GRAY, border=TERRA_INK, border_pt=0.6, dash="dash")
    add_label(slide, bx + 2.13, leg_y, 1.38, 0.16, "Stalled (~30 Lanes)", font_size=7.0, color=CHARCOAL)

    gx0 = bx + 0.34
    gy0 = wy2 + 0.46
    gh0 = 1.00
    add_rect(slide, bx + 0.08, gy0, 0.22, gh0, "32\nLn",
             fill=WHITE, border=CHARCOAL, border_pt=0.8, font_size=7.0, bold=True, color=CHARCOAL, margin_lr=0.0, line_spacing=0.95)

    clean_cols = {1, 6}
    cx = gx0
    w_cl, w_dn, w_st = 0.22, 0.11, 0.22
    for r in range(10):
        if r in clean_cols:
            add_rect(slide, cx, gy0, w_cl - 0.03, gh0, "", fill=BLUE_BAR, border=BLUE_INK, border_pt=0.65)
            cx += w_cl
        else:
            add_rect(slide, cx, gy0, w_dn, gh0, "", fill=BLUE_BAR, border=BLUE_INK, border_pt=0.6)
            sx_i = cx + w_dn
            add_rect(slide, sx_i, gy0, w_st - 0.03, gh0, "", fill=BG_GRAY, border=TERRA_INK, border_pt=0.65, dash="dash")
            oy_i = gy0 + ((r * 3) % 5) * 0.15 + 0.08
            add_rect(slide, sx_i + 0.02, oy_i, w_st - 0.07, 0.13, "", fill=TERRA_BAR, border=TERRA_INK, border_pt=0.6)
            cx += (w_dn + w_st)

    add_rect(slide, bx + 0.10, wy2 + 1.54, bw - 0.20, 0.32,
             "P(row diverges) = 1 - (1 - 0.0132)^128 = 81.8%",
             fill=TERRA_TINT, border=TERRA_INK, border_pt=0.8, font_size=7.4, bold=True, color=TERRA_INK, margin_lr=0.02)
    add_rect(slide, bx + 0.10, wy2 + 1.91, bw - 0.20, 0.30,
             "In-Loop Votes + 1B Loads + Halved Batching (2 Rows)",
             fill=BG_SUBTLE, border=MUTED, border_pt=0.8, font_size=7.1, color=CHARCOAL, margin_lr=0.02)

    add_rect(slide, bx, by + 3.46, bw, 0.36,
             "17%–43% Slower vs. 4b-BP4  (1.21–1.48 ms)",
             fill=TERRA_TINT, border=TERRA_INK, border_pt=1.0, font_size=7.8, bold=True, color=TERRA_INK)

    # ================= PANEL (c): ZipCake Algebraic Decoupling =================
    zx, zy, zw = 7.60, 0.08, W - 7.60 - 0.14
    add_label(slide, zx, zy, zw, 0.24,
              "(c) ZipCake: Algebraic Decoupling (Ours)",
              font_size=9.5, bold=True, color=SAGE_INK)

    # Top left HBM summary + Top right clean 8-slot Width-8 bar (ZERO overlapping numbers!)
    zh_y, zh_h = zy + 0.30, 0.68
    add_rect(slide, zx, zh_y, 1.38, zh_h, "", fill=BG_SUBTLE, border=SAGE_INK, border_pt=0.9)
    draw_hbm_icon(slide, zx + 0.08, zh_y + 0.08, 0.36, 0.26)
    add_label(slide, zx + 0.48, zh_y + 0.06, 0.86, 0.30, "2,878 B/tile\n11.24 b/e", font_size=7.0, bold=True, color=SAGE_INK)
    add_label(slide, zx + 0.04, zh_y + 0.40, 1.30, 0.24, "ph Inline · 0 B Temp", font_size=7.0, bold=True, color=BLACK, align=PP_ALIGN.CENTER)

    zw8_x, zw8_w = zx + 1.44, zw - 1.44
    add_rect(slide, zw8_x, zh_y, zw8_w, zh_h, "", fill=SAGE_TINT, border=SAGE_INK, border_pt=0.9)
    add_label(slide, zw8_x + 0.04, zh_y + 0.03, zw8_w - 0.08, 0.18,
              "Width-8 (All 8 Codes, 0 ESC) -> 0.66% Tail",
              font_size=7.1, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)
    b8_w = (zw8_w - 0.74) / 8.0
    yb8 = zh_y + 0.26
    for i in range(8):
        xi = zw8_x + 0.08 + i * b8_w
        add_rect(slide, xi, yb8, b8_w - 0.025, 0.32, str(i),
                 fill=SAGE_BAR, border=SAGE_INK, border_pt=0.65, font_size=7.1, bold=True, color=WHITE, margin_lr=0.0)
    add_rect(slide, zw8_x + 0.10 + 8 * b8_w, yb8, 0.56, 0.32, "0.66%",
             fill=TERRA_TINT, border=TERRA_INK, border_pt=0.9, font_size=7.1, bold=True, color=TERRA_INK, margin_lr=0.0)

    # Middle GPU SM Two-Phase Decoupled Warp Engine + 5 CTAs/SM bar
    zm_y, zm_h = zy + 1.06, 2.30
    add_rect(slide, zx, zm_y, zw, zm_h, "", fill=WHITE, border=SAGE_INK, border_pt=1.2)
    add_label(slide, zx + 0.06, zm_y + 0.04, zw - 0.12, 0.18,
              "Two-Phase Decoupled Warp + Aliased Epilogue SRAM",
              font_size=7.4, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    # Inline legend matching Panel (b)
    zleg_y = zm_y + 0.24
    add_rect(slide, zx + 0.16, zleg_y + 0.02, 0.12, 0.11, "", fill=BLUE_BAR, border=BLUE_INK, border_pt=0.6)
    add_label(slide, zx + 0.32, zleg_y, 1.38, 0.16, "All 32 Lanes Lockstep", font_size=7.0, color=BLUE_INK, bold=True)
    add_oval(slide, zx + 1.88, zleg_y + 0.075, 0.055, 0.055, "", fill=WHITE, border=TERRA_INK, border_pt=0.95)
    add_label(slide, zx + 1.98, zleg_y, 1.72, 0.16, "= Finite Placeholder (ph)", font_size=7.0, color=TERRA_INK, bold=True)

    # Phase 1: 4 lockstep 4-row blocks
    zp1_y, zp1_h = zm_y + 0.46, 0.96
    add_rect(slide, zx + 0.08, zp1_y, 0.22, zp1_h, "32\nLn",
             fill=WHITE, border=CHARCOAL, border_pt=0.8, font_size=7.0, bold=True, color=CHARCOAL, margin_lr=0.0, line_spacing=0.95)

    b4_x0 = zx + 0.34
    b4_w = 0.38
    row_lbls = ["R0–3", "R4–7", "R8–11", "R12–15"]
    for bi in range(4):
        bx_i = b4_x0 + bi * (b4_w + 0.03)
        is_ev = (bi % 2 == 0)
        add_rect(slide, bx_i, zp1_y, b4_w, zp1_h, row_lbls[bi],
                 fill=BLUE_TINT if is_ev else BLUE_BAR, border=BLUE_INK, border_pt=0.8,
                 font_size=7.0, bold=True, color=BLUE_INK if is_ev else WHITE, valign=MSO_ANCHOR.BOTTOM, margin_lr=0.0, margin_tb=0.06)
        add_oval(slide, bx_i + b4_w * 0.5, zp1_y + 0.18 + (bi % 2) * 0.22, 0.07, 0.07, "",
                 fill=WHITE, border=TERRA_INK, border_pt=1.0)
    add_label(slide, b4_x0, zp1_y + zp1_h + 0.03, 4 * (b4_w + 0.03), 0.18,
              "Phase 1: 4-Row Lockstep (0 Stalls)", font_size=7.0, bold=True, color=BLUE_INK, align=PP_ALIGN.CENTER)

    # Phase 2: 1-Shot OOB -> K-OOB & V-OOB
    zoob_x = b4_x0 + 4 * (b4_w + 0.03) + 0.14
    add_arrow(slide, zoob_x - 0.13, zp1_y + zp1_h * 0.5, zoob_x - 0.01, zp1_y + zp1_h * 0.5, color=BLACK, width_pt=1.2)
    add_rect(slide, zoob_x, zp1_y, 0.66, zp1_h * 0.46, "OOB\n~13.6/32",
             fill=TERRA_TINT, border=TERRA_INK, border_pt=0.9, font_size=6.8, bold=True, color=TERRA_INK, margin_lr=0.0)
    add_rect(slide, zoob_x, zp1_y + zp1_h * 0.50, 0.66, zp1_h * 0.50, "Idle",
             fill=BG_GRAY, border=MUTED, border_pt=0.7, font_size=7.0, color=MUTED, margin_lr=0.0)

    ztx = zoob_x + 0.74
    ztw = zx + zw - 0.08 - ztx
    add_arrow(slide, zoob_x + 0.66, zp1_y + 0.22, ztx - 0.01, zp1_y + 0.22, color=TERRA_INK, width_pt=1.0)
    add_rect(slide, ztx, zp1_y, ztw, 0.44, "K -> S[4x16]\npre-Softmax",
             fill=WHITE, border=BLUE_INK, border_pt=0.8, font_size=6.8, bold=True, color=BLUE_INK, margin_lr=0.01)
    add_arrow(slide, zoob_x + 0.66, zp1_y + 0.72, ztx - 0.01, zp1_y + 0.72, color=SAGE_INK, width_pt=1.0)
    add_rect(slide, ztx, zp1_y + 0.48, ztw, 0.48, "V -> 8K SRAM\n~10/32 Fold",
             fill=SAGE_TINT, border=SAGE_INK, border_pt=0.9, font_size=6.8, bold=True, color=SAGE_INK, margin_lr=0.01)
    add_label(slide, zoob_x - 0.02, zp1_y + zp1_h + 0.03, ztx + ztw - zoob_x + 0.04, 0.18,
              "Phase 2: 1-Shot OOB (<10^-5 ovf)", font_size=7.0, bold=True, color=TERRA_INK, align=PP_ALIGN.CENTER)

    # Bottom SM occupancy bar inside SM box
    draw_cta_slots_bar(slide, zx + 0.10, zm_y + 1.70, zw - 0.20, 0.30, active_ctas=5, max_slots=5, active_fill=SAGE_BAR, active_border=SAGE_INK)
    add_label(slide, zx + 0.10, zm_y + 2.02, zw - 0.20, 0.22,
              "9.2 KB SRAM -> 5 CTAs/SM (96 Regs, 0 Spill)",
              font_size=7.2, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    add_rect(slide, zx, zy + 3.46, zw, 0.36,
             "1.423x Lossless · 1.35x–1.43x SDPA · Beats 4b-BP4",
             fill=SAGE_TINT, border=SAGE_INK, border_pt=1.1, font_size=7.7, bold=True, color=SAGE_INK)


# ---------------------------------------------------------------------------
# Figure 2: FlashAttention-Style GPU Memory Hierarchy & Tiled Matrix Dataflow
# Canvas: 11.6" x 4.40"
# Zero arrow-over-text intersections; numbered step badges 1..5 trace one tile.
# ---------------------------------------------------------------------------
def build_fig2_on_slide(slide):
    W, H = 11.6, 4.40
    add_rect(slide, 0, 0, W, H, "", fill=WHITE, border=None)

    add_label(slide, 0.14, 0.04, W - 0.28, 0.22,
              "Physical GPU Memory Hierarchy & Tiled Operator Dataflow  (64x128 CTA Tile, 4 Warps, 32 Lanes, G = 4)",
              font_size=9.8, bold=True, color=BLACK)

    # ================= LEFT ZONE: OFF-CHIP HBM (x = 0.14 .. 2.86) =================
    hx, hy, hw, hh = 0.14, 0.30, 2.72, 4.00
    add_rect(slide, hx, hy, hw, hh, "", fill=BG_SUBTLE, border=MUTED, border_pt=0.9, dash="dash")
    draw_hbm_icon(slide, hx + 0.10, hy + 0.07, 0.42, 0.28)
    add_label(slide, hx + 0.56, hy + 0.06, 2.08, 0.30,
              "Off-Chip HBM (1.1–1.5 TB/s)\n2,878 B / Warp Tile (11.24 b/e)",
              font_size=7.2, bold=True, color=BLACK)

    # Q [4x128] in HBM
    draw_matrix_grid(slide, hx + 0.34, hy + 0.46, 1.48, 0.30, rows=2, cols=8, fill=WHITE, border=BLACK,
                     highlight_cols=[1], highlight_fill=BLUE_TINT, label="Q [4x128] (1 KB)", label_font=7.0, left_dim="4")

    # KV Cache [S x 128] -> CTA 64x128 -> 4 Warps
    add_label(slide, hx + 0.08, hy + 0.82, hw - 0.16, 0.16,
              "KV Cache [S x 128] (Tile Loop t=0..S/64-1)", font_size=7.0, bold=True, color=BLUE_INK, align=PP_ALIGN.CENTER)
    wt_y = hy + 1.00
    add_rect(slide, hx + 0.10, wt_y, hw - 0.20, 0.72, "", fill=WHITE, border=BLUE_INK, border_pt=1.0)
    add_label(slide, hx + 0.14, wt_y + 0.02, hw - 0.28, 0.15, "CTA Tile t [64x128] -> 4 Warps:", font_size=6.8, bold=True, color=BLUE_INK)
    for wi in range(4):
        draw_matrix_grid(slide, hx + 0.16, wt_y + 0.19 + wi * 0.125, hw - 0.32, 0.105, rows=1, cols=8,
                         fill=SAGE_TINT if wi == 0 else BLUE_TINT, border=SAGE_INK if wi == 0 else BLUE_INK,
                         label=f"W{wi}: 16x128", label_font=6.8, border_pt=0.55)

    # 4 Compressed HBM Planes for 1 Warp Tile (16x128)
    add_label(slide, hx + 0.08, wt_y + 0.76, hw - 0.16, 0.16,
              "4 Planes / Warp Tile (Width-8, 0 ESC):", font_size=7.0, bold=True, color=CHARCOAL, align=PP_ALIGN.CENTER)
    p1_y = wt_y + 0.94
    draw_matrix_grid(slide, hx + 0.10, p1_y, 0.76, 0.28, rows=2, cols=6, fill=WHITE, border=BLUE_INK, highlight_cols=[1], highlight_fill=BLUE_TINT)
    add_rect(slide, hx + 0.90, p1_y, hw - 1.00, 0.28, "Low 8b: 2,048 B",
             fill=BLUE_TINT, border=BLUE_INK, border_pt=0.75, font_size=7.0, bold=True, color=BLUE_INK, margin_lr=0.01)

    p2_y = p1_y + 0.32
    draw_matrix_grid(slide, hx + 0.10, p2_y, 0.76, 0.28, rows=2, cols=6, fill=SAGE_TINT, border=SAGE_INK,
                     sparse_dots=[(0, 2), (1, 4)], hollow_dots=True)
    add_rect(slide, hx + 0.90, p2_y, hw - 1.00, 0.28, "Exp 3b: 768 B (o=ph)",
             fill=SAGE_TINT, border=SAGE_INK, border_pt=0.75, font_size=7.0, bold=True, color=SAGE_INK, margin_lr=0.01)

    p3_y = p2_y + 0.32
    add_rect(slide, hx + 0.10, p3_y, hw - 0.20, 0.22, "Baselines b_c: 128 B/head (32b/lane)",
             fill=WHITE, border=BLACK, border_pt=0.7, font_size=6.8, margin_lr=0.01)

    p4_y = p3_y + 0.26
    draw_packet_strip(slide, hx + 0.10, p4_y + 0.01, 0.76, 0.22, n_blocks=4)
    add_rect(slide, hx + 0.90, p4_y, hw - 1.00, 0.24, "OOB: ~13.6x4B (0.66%)",
             fill=TERRA_TINT, border=TERRA_INK, border_pt=0.8, font_size=6.9, bold=True, color=TERRA_INK, margin_lr=0.01)

    p5_y = p4_y + 0.27
    add_rect(slide, hx + 0.10, p5_y, (hw - 0.20) * 0.42, 0.21, "[31:16] BF16", fill=WHITE, border=TERRA_INK, border_pt=0.7, font_size=6.6, bold=True, color=TERRA_INK, margin_lr=0.0)
    add_rect(slide, hx + 0.10 + (hw - 0.20) * 0.42, p5_y, (hw - 0.20) * 0.12, 0.21, "0", fill=BG_GRAY, border=MUTED, border_pt=0.6, font_size=6.6, color=MUTED, margin_lr=0.0)
    add_rect(slide, hx + 0.10 + (hw - 0.20) * 0.54, p5_y, (hw - 0.20) * 0.23, 0.21, "[10:7] r", fill=WHITE, border=BLACK, border_pt=0.7, font_size=6.6, bold=True, margin_lr=0.0)
    add_rect(slide, hx + 0.10 + (hw - 0.20) * 0.77, p5_y, (hw - 0.20) * 0.23, 0.21, "[6:0] c", fill=BLUE_TINT, border=BLUE_INK, border_pt=0.7, font_size=6.6, bold=True, color=BLUE_INK, margin_lr=0.0)

    # Out O [4x128] in HBM at bottom-left
    draw_matrix_grid(slide, hx + 0.34, hy + 3.44, 1.56, 0.34, rows=2, cols=8, fill=SAGE_TINT, border=SAGE_INK,
                     label="Out O [4x128] (1 KB)", label_font=7.0, label_color=SAGE_INK, left_dim="4")
    add_label(slide, hx + 0.10, hy + 3.80, hw - 0.20, 0.16, "0 B HBM Materialization", font_size=7.0, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    # ================= RIGHT DIE: ON-CHIP GPU SM (x = 3.08 .. 11.46) =================
    sm_x, sm_y, sm_w, sm_h = 3.08, 0.30, W - 3.08 - 0.14, 4.00
    add_rect(slide, sm_x, sm_y, sm_w, sm_h, "", fill=WHITE, border=SAGE_INK, border_pt=1.2)
    add_label(slide, sm_x + 0.08, sm_y + 0.04, sm_w - 0.16, 0.18,
              "On-Chip GPU SM:  1 CTA = 4 Warps (128 Thr)  |  5 CTAs/SM  |  32 Lanes/Warp x 4 Cols = 128 Ch",
              font_size=7.7, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    # ---------------- TIER 1 (UPPER): Warp Registers (y = 0.56 .. 2.12) ----------------
    ry, rh = sm_y + 0.26, 1.56
    add_rect(slide, sm_x + 0.10, ry, sm_w - 0.20, rh, "", fill=BLUE_TINT, border=BLUE_INK, border_pt=1.0)
    add_label(slide, sm_x + 0.18, ry + 0.04, sm_w - 0.36, 0.18,
              "Tier 1 — Warp Register File (96 Regs/Thr, 0 Spill):  Phase 1 100% Lockstep Dense Compute",
              font_size=7.4, bold=True, color=BLUE_INK)

    # Left mini Lane Ownership badge
    lx_b = sm_x + 0.18
    add_rect(slide, lx_b, ry + 0.36, 0.94, 1.12, "", fill=WHITE, border=BLUE_INK, border_pt=0.8)
    add_label(slide, lx_b + 0.02, ry + 0.38, 0.90, 0.16, "Warp -> Lane", font_size=6.9, bold=True, color=BLUE_INK, align=PP_ALIGN.CENTER)
    for wi in range(4):
        draw_matrix_grid(slide, lx_b + 0.06, ry + 0.56 + wi * 0.13, 0.82, 0.11, rows=1, cols=8,
                         fill=SAGE_TINT if wi == 0 else WHITE, border=SAGE_INK if wi == 0 else CHARCOAL,
                         highlight_cols=[1] if wi == 0 else None, highlight_fill=BLUE_BAR,
                         label=f"W{wi} (16r)", label_font=6.8, border_pt=0.55)
    add_label(slide, lx_b + 0.02, ry + 1.11, 0.90, 0.34, "Lane l Owns\nCols [4l..+3]", font_size=6.8, bold=True, color=CHARCOAL, align=PP_ALIGN.CENTER)

    # 1. Q_reg [4x128] x K_ph^T [128x16]
    qx, qy, qw, qh = lx_b + 1.06, ry + 0.48, 0.98, 0.46
    draw_matrix_grid(slide, qx, qy, qw, qh, rows=4, cols=8, fill=WHITE, border=BLACK,
                     highlight_cols=[1], highlight_fill=BLUE_TINT, top_dim="4 x 128")
    add_label(slide, qx - 0.08, qy + qh + 0.04, qw + 0.16, 0.32,
              "Q_reg\n16 FP32/Lane", font_size=6.9, bold=True, color=BLACK, align=PP_ALIGN.CENTER)

    draw_op_circle(slide, qx + qw + 0.13, qy + 0.23, 0.10, "x", fill=WHITE, border=BLACK, font_size=7.4)

    kx, ky, kw, kh = qx + qw + 0.26, ry + 0.40, 0.96, 0.68
    draw_matrix_grid(slide, kx, ky, kw, kh, rows=8, cols=4, fill=WHITE, border=BLUE_INK,
                     highlight_cols=[0, 2], highlight_fill=BLUE_TINT,
                     sparse_dots=[(1, 0), (5, 1), (2, 2), (6, 3)], hollow_dots=True, top_dim="128 x 16")
    add_step_badge(slide, kx - 0.05, ky - 0.05, "1", accent=BLUE_INK, size=0.17)
    add_label(slide, kx - 0.12, ky + kh + 0.04, kw + 0.24, 0.32,
              "K_ph^T (16 BF16/l)\n(o = ph)", font_size=6.8, bold=True, color=BLUE_INK, align=PP_ALIGN.CENTER)

    # = sign to right of K_ph^T -> drops at eq_x = 6.72
    eq_x = kx + kw + 0.16
    draw_op_circle(slide, eq_x, ky + kh * 0.5, 0.11, "=", fill=WHITE, border=BLUE_INK, font_size=7.4, color=BLUE_INK)

    # Right Register Matmul: P x V_ph += O_reg
    vx, vy, vw, vh = 7.42, ry + 0.40, 1.06, 0.68
    draw_op_circle(slide, vx - 0.16, qy + 0.23, 0.10, "x", fill=WHITE, border=BLACK, font_size=7.4)

    draw_matrix_grid(slide, vx, vy, vw, vh, rows=8, cols=8, fill=WHITE, border=BLUE_INK,
                     highlight_cols=[1], highlight_fill=BLUE_TINT,
                     sparse_dots=[(1, 1), (4, 3), (6, 6), (2, 7)], hollow_dots=True, top_dim="16 x 128")
    add_step_badge(slide, vx - 0.05, vy - 0.05, "4", accent=SAGE_INK, size=0.17)
    add_label(slide, vx - 0.10, vy + vh + 0.04, vw + 0.20, 0.32,
              "V_ph (4 BF16/l/r)\nLockstep P x V_ph", font_size=6.8, bold=True, color=BLUE_INK, align=PP_ALIGN.CENTER)

    draw_op_circle(slide, vx + vw + 0.16, qy + 0.23, 0.105, "+=", fill=WHITE, border=SAGE_INK, font_size=6.8, color=SAGE_INK)

    ox, oy, ow, oh = vx + vw + 0.32, ry + 0.46, 1.24, 0.48
    draw_matrix_grid(slide, ox, oy, ow, oh, rows=4, cols=8, fill=WHITE, border=SAGE_INK,
                     highlight_cols=[1, 4, 6], highlight_fill=SAGE_TINT, top_dim="4 x 128")
    add_label(slide, ox - 0.06, oy + oh + 0.04, ow - 0.06, 0.32,
              "O_reg (Regs)\n16 FP32/Lane", font_size=6.9, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    # Outer Loop control badge at far-right of Register Tier
    lp_x = ox + ow + 0.14
    lp_w = sm_x + sm_w - 0.18 - lp_x
    add_rect(slide, lp_x, ry + 0.38, lp_w, 0.68,
             "Loop t < S/64\nNext KV Tile\nDone ->",
             fill=WHITE, border=BLACK, border_pt=0.85, font_size=6.8, bold=True, color=BLACK, margin_lr=0.01)

    # ---------------- TIER 2 (LOWER): On-Chip SRAM (9.2 KB / CTA, y = 2.24 .. 4.22) ----------------
    sy_t, sh_t = ry + rh + 0.12, 1.98
    add_rect(slide, sm_x + 0.10, sy_t, sm_w - 0.20, sh_t, "", fill=SAGE_TINT, border=SAGE_INK, border_pt=1.0)
    # Tier 2 label sits cleanly at the BOTTOM-LEFT of Tier 2 so NO vertical arrow ever crosses it!
    add_label(slide, sm_x + 0.18, sy_t + sh_t - 0.22, sm_w - 0.36, 0.18,
              "Tier 2 — On-Chip SRAM (9.2 KB / CTA, Time-Multiplexed):  Phase 2 1-Shot OOB Patch & Cross-Warp Epilogue",
              font_size=7.3, bold=True, color=SAGE_INK)

    # Bank 1 (Left, 1 KB Score/LSE Union): header confined strictly LEFT of x=6.30 so vertical corridors stay 100% clear!
    b1x, b1y, b1w, b1h = sm_x + 0.18, sy_t + 0.08, 4.18, 1.60
    add_rect(slide, b1x, b1y, b1w, b1h, "", fill=WHITE, border=BLUE_INK, border_pt=1.0)
    add_label(slide, b1x + 0.08, b1y + 0.05, 2.02, 0.18,
              "SRAM Bank 1 (1 KB Tail Union):", font_size=7.0, bold=True, color=BLUE_INK)
    add_label(slide, b1x + 0.08, b1y + 0.23, 1.70, 0.16,
              "Pre-Softmax Patch -> Softmax", font_size=6.8, color=CHARCOAL)

    # K-OOB strip + 32-lane active bitmap
    kox, koy = b1x + 0.10, b1y + 0.44
    add_step_badge(slide, kox - 0.04, koy - 0.04, "2", accent=TERRA_INK, size=0.17)
    draw_packet_strip(slide, kox + 0.14, koy, 0.76, 0.22, n_blocks=4)
    add_label(slide, kox - 0.02, koy + 0.24, 0.96, 0.18, "K-OOB (~13.6)", font_size=6.8, bold=True, color=TERRA_INK, align=PP_ALIGN.CENTER)
    draw_bitmap_strip(slide, kox + 0.04, koy + 0.46, 0.88, 0.20, [1, 4, 7, 10, 14, 17, 20, 23, 27, 30], total=32, active_fill=TERRA_BAR, active_border=TERRA_INK)
    add_label(slide, kox - 0.04, koy + 0.68, 1.04, 0.34, "~13.6/32 Lanes\nQ_shfl + Add", font_size=6.8, bold=True, color=TERRA_INK, align=PP_ALIGN.CENTER)

    # + circle into S [4x16]
    s_mx, s_my, s_mw, s_mh = kox + 1.24, b1y + 0.56, 0.90, 0.48
    draw_op_circle(slide, kox + 1.07, s_my + 0.24, 0.10, "+", fill=TERRA_TINT, border=TERRA_INK, font_size=7.6, color=TERRA_INK)
    add_arrow(slide, kox + 0.90, koy + 0.14, kox + 0.98, s_my + 0.24, color=TERRA_INK, width_pt=1.0)
    add_arrow(slide, kox + 1.17, s_my + 0.24, s_mx, s_my + 0.24, color=TERRA_INK, width_pt=1.1)

    draw_matrix_grid(slide, s_mx, s_my, s_mw, s_mh, rows=4, cols=8, fill=WHITE, border=BLUE_INK,
                     sparse_dots=[(0, 2), (1, 5), (2, 1), (3, 7)], dot_fill=TERRA_BAR, top_dim="S [4x16]")
    add_label(slide, s_mx - 0.06, s_my + s_mh + 0.04, s_mw + 0.12, 0.32, "Exact Scores\nPre-Softmax", font_size=6.8, bold=True, color=BLUE_INK, align=PP_ALIGN.CENTER)

    # Softmax -> P [4x16]
    add_arrow(slide, s_mx + s_mw + 0.02, s_my + 0.24, s_mx + s_mw + 0.14, s_my + 0.24, color=BLACK, width_pt=1.0)
    sm1_x = s_mx + s_mw + 0.16
    add_rect(slide, sm1_x, s_my + 0.02, 0.62, 0.44, "Softmax\n(m, l)", fill=SAGE_TINT, border=SAGE_INK, border_pt=0.9, font_size=6.8, bold=True, color=SAGE_INK, margin_lr=0.0)
    add_arrow(slide, sm1_x + 0.63, s_my + 0.24, sm1_x + 0.75, s_my + 0.24, color=SAGE_INK, width_pt=1.0)

    p_mx, p_my, p_mw, p_mh = sm1_x + 0.77, s_my, 0.86, 0.48
    draw_matrix_grid(slide, p_mx, p_my, p_mw, p_mh, rows=4, cols=8, fill=SAGE_TINT, border=SAGE_INK, top_dim="P [4x16]")
    add_label(slide, p_mx - 0.06, p_my + p_mh + 0.04, p_mw + 0.12, 0.32, "Exact Weights\nTo V Phase", font_size=6.8, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    # Inter-Tier Vertical Arrows in RESERVED EMPTY CORRIDORS (Zero text crossed!):
    # 1. = node (eq_x=6.72) drops down to y=2.16 (gap between Tier 1 & Tier 2), goes LEFT to x=5.12 (center of S[4x16]), drops cleanly into S[4x16] top_dim gap!
    add_ortho_arrow(slide, [(eq_x, ky + kh * 0.5 + 0.11), (eq_x, ry + rh + 0.04), (s_mx + s_mw * 0.5, ry + rh + 0.04), (s_mx + s_mw * 0.5, s_my - 0.18)],
                    color=BLUE_INK, width_pt=1.35)
    # 2. P[4x16] rises from x = 7.00 (RIGHT of Bank 1 header which ends at x=5.36, and LEFT of V_ph) straight up through gap to V_ph *!
    p_exit_x = p_mx + p_mw * 0.5
    add_ortho_arrow(slide, [(p_exit_x, p_my - 0.18), (p_exit_x, qy + 0.23), (vx - 0.26, qy + 0.23)],
                    color=SAGE_INK, width_pt=1.35)

    # Bank 2 (Right, 8 KB Aliased Shared Output): Header placed neatly inside left-center of Bank 2 away from fold arrow & loop-exit arrow!
    b2x, b2y, b2w, b2h = b1x + b1w + 0.14, b1y, sm_x + sm_w - 0.18 - (b1x + b1w + 0.14), b1h
    add_rect(slide, b2x, b2y, b2w, b2h, "", fill=WHITE, border=SAGE_INK, border_pt=1.0)
    add_label(slide, b2x + 0.08, b2y + 0.05, 2.02, 0.18,
              "SRAM Bank 2 (8 KB Aliased):", font_size=7.0, bold=True, color=SAGE_INK)
    add_label(slide, b2x + 0.08, b2y + 0.22, 1.98, 0.16,
              "V-OOB Scratchpad  |  Epilogue", font_size=6.8, color=CHARCOAL)

    ep_div_x = b2x + 2.28
    add_line(slide, ep_div_x, b2y + 0.22, ep_div_x, b2y + b2h - 0.06, color=SAGE_INK, width_pt=0.9, dash="dash")

    # Left Half of Bank 2: V-OOB -> O_smem -> Dirty Bitmap -> Fold UP
    vox, voy = b2x + 0.08, b2y + 0.42
    add_step_badge(slide, vox - 0.02, voy - 0.03, "3", accent=TERRA_INK, size=0.17)
    draw_packet_strip(slide, vox + 0.16, voy, 0.66, 0.21, n_blocks=3)
    add_label(slide, vox - 0.02, voy + 0.23, 0.86, 0.30, "V-OOB\n(~13.6x4B)", font_size=6.8, bold=True, color=TERRA_INK, align=PP_ALIGN.CENTER)

    osmx, osmy, osmw, osmh = vox + 0.94, b2y + 0.56, 1.16, 0.44
    # P dashed arrow routed cleanly below V-OOB label along y = b2y + 1.00 into bottom-left of O_smem
    add_ortho_arrow(slide, [(p_mx + p_mw, s_my + 0.28), (b1x + b1w + 0.07, s_my + 0.28), (b1x + b1w + 0.07, b2y + 1.02), (osmx, b2y + 1.02)],
                    color=SAGE_INK, width_pt=1.0, dash="dash")

    add_arrow(slide, vox + 0.82, voy + 0.11, osmx, osmy + 0.11, color=TERRA_INK, width_pt=1.0)
    draw_matrix_grid(slide, osmx, osmy, osmw, osmh, rows=4, cols=8, fill=WHITE, border=TERRA_INK,
                     highlight_cols=[1, 3, 6], highlight_fill=SAGE_TINT,
                     sparse_dots=[(0, 1), (2, 3), (3, 3), (1, 6)], dot_fill=TERRA_BAR,
                     top_dim="O_smem [4x128]")

    dirty_32 = [2, 5, 9, 12, 15, 19, 22, 25, 28, 30]
    draw_bitmap_strip(slide, osmx, osmy + osmh + 0.08, osmw, 0.18, dirty_32, total=32, active_fill=SAGE_BAR, active_border=SAGE_INK)
    add_label(slide, osmx - 0.08, osmy + osmh + 0.27, osmw + 0.16, 0.24,
              "Dirty Bitmap (~10/32 -> 0.0)", font_size=6.8, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    # Step 5 fold arrow rises at fold_x = osmx + osmw - 0.06 (to the RIGHT of Bank 2 header!) into RIGHT edge of O_reg!
    fold_x = osmx + osmw - 0.06
    o_fold_entry_x = ox + ow - 0.10
    add_ortho_arrow(slide, [(fold_x, osmy), (fold_x, ry + rh + 0.04), (o_fold_entry_x, ry + rh + 0.04), (o_fold_entry_x, oy + oh)],
                    color=SAGE_INK, width_pt=1.45)
    add_step_badge(slide, fold_x - 0.09, ry + rh - 0.04, "5", accent=SAGE_INK, size=0.18)

    # Right Half of Bank 2: Cross-Warp Epilogue
    ep_x0 = ep_div_x + 0.10
    ep_w = b2x + b2w - 0.10 - ep_x0
    for wi in range(4):
        draw_matrix_grid(slide, ep_x0, b2y + 0.36 + wi * 0.145, 0.72, 0.125, rows=1, cols=4,
                         fill=SAGE_TINT if wi == 0 else BLUE_TINT, border=CHARCOAL, label=f"W{wi}+LSE", label_font=6.8, border_pt=0.6)
    draw_op_circle(slide, ep_x0 + 1.02, b2y + 0.65, 0.13, "Σ", fill=SAGE_TINT, border=SAGE_INK, font_size=8.4, color=SAGE_INK)
    add_arrow(slide, ep_x0 + 0.72, b2y + 0.65, ep_x0 + 0.89, b2y + 0.65, color=BLACK, width_pt=1.0)
    add_arrow(slide, ep_x0 + 1.02, b2y + 0.78, ep_x0 + 1.02, b2y + 0.98, color=SAGE_INK, width_pt=1.1)
    draw_matrix_grid(slide, ep_x0 + 0.10, b2y + 1.00, ep_w - 0.16, 0.44, rows=4, cols=6,
                     fill=SAGE_TINT, border=SAGE_INK, label="O [4x128] BF16", label_fill=WHITE, label_font=6.9, label_color=SAGE_INK)

    # Downward loop exit arrow enters cleanly at top of W0+LSE RIGHT of Bank 2 label!
    add_ortho_arrow(slide, [(lp_x + 0.36, ry + 1.06), (lp_x + 0.36, b2y + 0.16), (ep_x0 + 0.56, b2y + 0.16), (ep_x0 + 0.56, b2y + 0.36)],
                    color=BLACK, width_pt=1.1)

    # ================= INTER-TIER HBM <-> SM DATA BUS ARROWS =================
    add_ortho_arrow(slide, [(hx + 1.82, hy + 0.61), (sm_x - 0.08, hy + 0.61), (sm_x - 0.08, ry + 0.28), (qx + 0.16, ry + 0.28), (qx + 0.16, qy)],
                    color=BLACK, width_pt=1.15)
    add_ortho_arrow(slide, [(hx + hw - 0.10, p2_y + 0.14), (sm_x - 0.06, p2_y + 0.14), (sm_x - 0.06, ry + 0.90), (lx_b, ry + 0.90)],
                    color=BLUE_INK, width_pt=1.4)
    add_ortho_arrow(slide, [(hx + hw - 0.10, p4_y + 0.12), (sm_x - 0.04, p4_y + 0.12), (sm_x - 0.04, koy + 0.11), (kox + 0.14, koy + 0.11)],
                    color=TERRA_INK, width_pt=1.4)
    add_ortho_arrow(slide, [(ep_x0 + 0.62, b2y + 1.44), (ep_x0 + 0.62, 4.25), (2.76, 4.25), (2.76, hy + 3.61), (hx + 1.90, hy + 3.61)],
                    color=SAGE_INK, width_pt=1.4)


# ---------------------------------------------------------------------------
# Figure 3: SM CTA Occupancy & Time-Multiplexed SRAM Lifecycle
# Canvas: 11.6" x 3.65"
# Uses unambiguous stage names: "KV Tile-Loop Stage" -> "Cross-Warp Epilogue Stage".
# ---------------------------------------------------------------------------
def build_fig3_on_slide(slide):
    W, H = 11.6, 3.65
    add_rect(slide, 0, 0, W, H, "", fill=WHITE, border=None)
    add_line(slide, 4.48, 0.10, 4.48, H - 0.10, color=MUTED, width_pt=0.9, dash="dash")

    # ================= LEFT: Resource Budget & SM CTA Slots =================
    lx, ly, lw = 0.14, 0.10, 4.20
    add_label(slide, lx, ly, lw, 0.24,
              "(a) Per-CTA Resource Budget & SM Occupancy (G=4)",
              font_size=9.8, bold=True, color=BLACK)

    add_label(slide, lx, ly + 0.30, lw, 0.20,
              "Warp Register File: 96 Regs/Thread (0 B Spill Across Tiles)", font_size=7.8, bold=True, color=CHARCOAL)
    rf_y = ly + 0.52
    add_rect(slide, lx, rf_y, lw * 0.20, 0.36, "Q_reg\n16 regs", fill=BLUE_TINT, border=BLUE_INK, border_pt=0.9, font_size=7.0, bold=True, color=BLUE_INK)
    add_rect(slide, lx + lw * 0.21, rf_y, lw * 0.20, 0.36, "O_reg\n16 regs", fill=SAGE_TINT, border=SAGE_INK, border_pt=0.9, font_size=7.0, bold=True, color=SAGE_INK)
    add_rect(slide, lx + lw * 0.42, rf_y, lw * 0.14, 0.36, "m, l\n8 regs", fill=WHITE, border=BLACK, border_pt=0.9, font_size=7.0, bold=True)
    add_rect(slide, lx + lw * 0.57, rf_y, lw * 0.43, 0.36, "Unpack & OOB Patch (Reused)", fill=BG_SUBTLE, border=CHARCOAL, border_pt=0.9, font_size=7.0, color=CHARCOAL)

    add_label(slide, lx, ly + 0.98, lw, 0.20,
              "On-Chip Shared Memory (48 KB SM Cap -> Active CTAs/SM):", font_size=7.8, bold=True, color=BLACK)

    # Separate Buffer -> 17.2 KB -> Only 2 CTAs/SM
    add_rect(slide, lx, ly + 1.22, lw, 0.96, "", fill=BG_SUBTLE, border=TERRA_INK, border_pt=0.9, dash="dash")
    add_label(slide, lx + 0.08, ly + 1.24, lw - 0.16, 0.20,
              "Naive Separate V-Patch: 17.2 KB/CTA -> Only 2 CTAs/SM", font_size=7.6, bold=True, color=TERRA_INK)
    add_rect(slide, lx + 0.08, ly + 1.46, 1.44, 0.28, "Epilogue O (8 KB)", fill=BLUE_TINT, border=BLUE_INK, border_pt=0.8, font_size=7.0, color=BLUE_INK)
    add_rect(slide, lx + 1.56, ly + 1.46, 1.44, 0.28, "V-Patch (8 KB)", fill=TERRA_TINT, border=TERRA_INK, border_pt=0.8, font_size=7.0, bold=True, color=TERRA_INK)
    add_rect(slide, lx + 3.04, ly + 1.46, 1.08, 0.28, "Tail (1 KB)", fill=WHITE, border=BLACK, border_pt=0.8, font_size=7.0)
    draw_cta_slots_bar(slide, lx + 0.08, ly + 1.80, lw - 0.16, 0.32, active_ctas=2, max_slots=5, active_fill=TERRA_BAR, active_border=TERRA_INK)

    # ZipCake Dual-Purpose Reuse -> 9.2 KB -> 5 CTAs/SM
    add_rect(slide, lx, ly + 2.28, lw, 1.16, "", fill=SAGE_TINT, border=SAGE_INK, border_pt=1.1)
    add_label(slide, lx + 0.08, ly + 2.30, lw - 0.16, 0.20,
              "ZipCake Aliased Reuse: 9.2 KB/CTA -> 5 CTAs/SM (2.5x)", font_size=7.6, bold=True, color=SAGE_INK)
    add_rect(slide, lx + 0.08, ly + 2.54, 2.38, 0.32, "Aliased Shared O Buffer (8.0 KB)",
             fill=WHITE, border=SAGE_INK, border_pt=1.0, font_size=7.2, bold=True, color=SAGE_INK)
    add_rect(slide, lx + 2.52, ly + 2.54, 1.60, 0.32, "Score/LSE Union (1.0 KB)",
             fill=WHITE, border=BLUE_INK, border_pt=1.0, font_size=7.2, bold=True, color=BLUE_INK)
    draw_cta_slots_bar(slide, lx + 0.08, ly + 2.94, lw - 0.16, 0.40, active_ctas=5, max_slots=5, active_fill=SAGE_BAR, active_border=SAGE_INK)

    # ================= RIGHT: Time-Multiplexed 9.2 KB SRAM Lifecycle =================
    rx, ry, rw = 4.66, 0.10, W - 4.66 - 0.14
    add_label(slide, rx, ry, rw, 0.24,
              "(b) Time-Multiplexed 9.2 KB SRAM Lifecycle (Disjoint Stage Reuse)",
              font_size=9.8, bold=True, color=BLACK)

    ph1_x, ph1_y, ph1_w, ph1_h = rx, ry + 0.30, 3.04, 3.14
    ph2_x, ph2_y, ph2_w, ph2_h = rx + 3.76, ry + 0.30, 3.04, 3.14

    # Left: KV Tile-Loop Stage
    add_rect(slide, ph1_x, ph1_y, ph1_w, ph1_h, "", fill=BG_SUBTLE, border=BLACK, border_pt=1.0)
    add_label(slide, ph1_x + 0.08, ph1_y + 0.05, ph1_w - 0.16, 0.20,
              "KV Tile-Loop Stage (Active per Tile)", font_size=8.2, bold=True, color=BLACK, align=PP_ALIGN.CENTER)

    add_rect(slide, ph1_x + 0.12, ph1_y + 0.32, ph1_w - 0.24, 0.90, "", fill=BLUE_TINT, border=BLUE_INK, border_pt=1.0)
    add_label(slide, ph1_x + 0.18, ph1_y + 0.35, ph1_w - 0.36, 0.18,
              "Tail Union (1 KB): 4 x Score/Prob [4x16]", font_size=7.2, bold=True, color=BLUE_INK)
    for wi in range(4):
        draw_matrix_grid(slide, ph1_x + 0.20 + wi * 0.67, ph1_y + 0.58, 0.58, 0.48, rows=2, cols=4,
                         fill=WHITE, border=BLUE_INK, sparse_dots=[(1, 3 if wi % 2 == 0 else 0)], dot_fill=TERRA_BAR,
                         label=f"W{wi}", label_font=7.0)

    add_rect(slide, ph1_x + 0.12, ph1_y + 1.32, ph1_w - 0.24, 1.70, "", fill=TERRA_TINT, border=TERRA_INK, border_pt=1.0)
    add_label(slide, ph1_x + 0.18, ph1_y + 1.35, ph1_w - 0.36, 0.18,
              "Shared O (8 KB): 4 Warps x [4x128] V-OOB", font_size=7.2, bold=True, color=TERRA_INK)
    draw_matrix_grid(slide, ph1_x + 0.22, ph1_y + 1.60, ph1_w - 0.44, 0.70, rows=4, cols=10,
                     fill=WHITE, border=TERRA_INK, highlight_cols=[2, 6, 8], highlight_fill=SAGE_TINT,
                     sparse_dots=[(0, 2), (2, 6), (3, 6), (1, 8)], dot_fill=TERRA_BAR)
    dirty_cols = [6, 7, 19, 20, 21, 25, 26, 27]
    draw_bitmap_strip(slide, ph1_x + 0.22, ph1_y + 2.40, ph1_w - 0.44, 0.20, dirty_cols, total=32)
    add_label(slide, ph1_x + 0.16, ph1_y + 2.66, ph1_w - 0.32, 0.28,
              "Dirty Bitmap (~10/32) -> Fold to O_reg & Zero", font_size=7.0, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    # Gate between stages
    mid_x = (ph1_x + ph1_w + ph2_x) * 0.5
    add_arrow(slide, ph1_x + ph1_w, ph1_y + 0.77, ph2_x, ph1_y + 0.77, color=BLUE_INK, width_pt=1.4)
    add_arrow(slide, ph1_x + ph1_w, ph1_y + 2.15, ph2_x, ph1_y + 2.15, color=SAGE_INK, width_pt=1.4)
    add_rect(slide, mid_x - 0.33, ph1_y + 1.18, 0.66, 0.58,
             "Eager\nZeroing\n(== 0.0)", fill=WHITE, border=SAGE_INK, border_pt=1.1, font_size=7.0, bold=True, color=SAGE_INK, margin_lr=0.0)

    # Right: Cross-Warp Epilogue Stage
    add_rect(slide, ph2_x, ph2_y, ph2_w, ph2_h, "", fill=BG_SUBTLE, border=SAGE_INK, border_pt=1.1)
    add_label(slide, ph2_x + 0.08, ph2_y + 0.05, ph2_w - 0.16, 0.20,
              "Cross-Warp Epilogue Stage (Reused)", font_size=8.2, bold=True, color=SAGE_INK, align=PP_ALIGN.CENTER)

    add_rect(slide, ph2_x + 0.12, ph2_y + 0.32, ph2_w - 0.24, 0.90, "", fill=WHITE, border=BLUE_INK, border_pt=1.0)
    add_label(slide, ph2_x + 0.18, ph2_y + 0.35, ph2_w - 0.36, 0.18,
              "Tail Union (1 KB) -> 4-Warp LSE (64 B)", font_size=7.2, bold=True, color=BLUE_INK)
    for wi in range(4):
        draw_matrix_grid(slide, ph2_x + 0.20 + wi * 0.67, ph2_y + 0.60, 0.58, 0.44, rows=2, cols=1,
                         fill=BLUE_TINT, border=BLUE_INK, label=f"m{wi},l{wi}", label_font=7.0)

    add_rect(slide, ph2_x + 0.12, ph2_y + 1.32, ph2_w - 0.24, 1.10, "", fill=SAGE_TINT, border=SAGE_INK, border_pt=1.0)
    add_label(slide, ph2_x + 0.18, ph2_y + 1.35, ph2_w - 0.36, 0.18,
              "Shared Output (8 KB) -> Cross-Warp Sum", font_size=7.2, bold=True, color=SAGE_INK)
    draw_matrix_grid(slide, ph2_x + 0.22, ph2_y + 1.60, ph2_w - 0.44, 0.70, rows=4, cols=8,
                     fill=WHITE, border=SAGE_INK, highlight_rows=[0], highlight_fill=SAGE_TINT,
                     label="Sum_w (O_w / l_w)  4 x [4x128]", label_fill=WHITE, label_font=7.0, label_color=SAGE_INK)

    add_arrow(slide, ph2_x + ph2_w * 0.5, ph2_y + 2.44, ph2_x + ph2_w * 0.5, ph2_y + 2.60, color=BLACK, width_pt=1.1)
    add_rect(slide, ph2_x + 0.14, ph2_y + 2.62, (ph2_w - 0.36) * 0.5, 0.40,
             "Direct O [4x128] BF16", fill=BLUE_TINT, border=BLUE_INK, border_pt=0.9, font_size=7.0, bold=True, color=BLUE_INK)
    add_rect(slide, ph2_x + 0.22 + (ph2_w - 0.36) * 0.5, ph2_y + 2.62, (ph2_w - 0.36) * 0.5, 0.40,
             "Split-KV Partial (B=1)", fill=WHITE, border=BLACK, border_pt=0.9, font_size=7.0, color=CHARCOAL)


# ---------------------------------------------------------------------------
# Figure 4: Publication-Grade Vector Bar Charts (Causal Ablation + Equal-VRAM Serving)
# Canvas: 11.6" x 3.95"
# ---------------------------------------------------------------------------
def build_fig4_on_slide(slide, metrics):
    W, H = 11.6, 3.95
    add_rect(slide, 0, 0, W, H, "", fill=WHITE, border=None)

    def get_b2(key):
        return [r for r in metrics["gpu_runs"][key]["bench2_hbm_decode"]
                if r["B"] == 32 and r["S_kv"] == 16384 and r["G"] == 4][0]

    def get_b3(key, scen, meth):
        return [r for r in metrics["gpu_runs"][key]["bench3_capacity_serving"]
                if r["scenario"] == scen and r["method"] == meth][0]

    r50 = get_b2("5090_V5.3")
    rp = get_b2("PRO5000_V5.3")
    r50_smem = get_b2("5090_V5.1")
    rp_smem = get_b2("PRO5000_V5.1")
    r50_ie = get_b2("5090_V5")
    rp_ie = get_b2("PRO5000_V5")

    add_line(slide, 6.46, 0.14, 6.46, H - 0.14, color=LINE_GRAY, width_pt=0.9, dash="dash")

    # ================= PANEL (a): Breaking the 3-Bit Wall (7-Bar Ablation) =================
    px, py, pw, ph = 0.14, 0.12, 6.20, 3.70
    add_label(slide, px, py, pw, 0.24,
              "(a) Breaking the 3-Bit Wall: Decode Latency (B=32, G=4, S=16K, Lower Better)",
              font_size=9.7, bold=True, color=BLACK)

    cats = [
        ("Fused\nrANS", SLATE_BAR, r50["mod1_rans_reg_ms"], rp["mod1_rans_reg_ms"]),
        ("Tile-\n3b", OCHRE_INK, r50["mod2b_bp3_reg_ms"], rp["mod2b_bp3_reg_ms"]),
        ("SDPA", CHARCOAL, r50["sdpa_ms"], rp["sdpa_ms"]),
        ("3b-\nIE", TERRA_BAR, r50_ie["bp3head_reg_ms"], rp_ie["bp3head_reg_ms"]),
        ("3b-\nSMEM", AMBER_BAR, r50_smem["bp3head_reg_ms"], rp_smem["bp3head_reg_ms"]),
        ("4b-\nBP4", BLUE_BAR, r50["mod2a_bp4_reg_ms"], rp["mod2a_bp4_reg_ms"]),
        ("ZipCake", SAGE_BAR, r50["bp3head_reg_ms"], rp["bp3head_reg_ms"]),
    ]

    sub_w = (pw - 0.22) / 2.0
    configs = [
        ("RTX 5090 (1.51 TB/s)", px, 2.70, [0.0, 0.8, 1.6, 2.4], 2, r50["mod2a_bp4_reg_ms"]),
        ("RTX PRO 5000 (1.10 TB/s)", px + sub_w + 0.22, 3.90, [0.0, 1.2, 2.4, 3.6], 3, rp["mod2a_bp4_reg_ms"]),
    ]
    for title_g, gx, ymax, yticks, val_idx, bp4_val in configs:
        add_label(slide, gx + 0.36, py + 0.30, sub_w - 0.36, 0.20,
                  title_g, font_size=8.8, bold=True, color=CHARCOAL, align=PP_ALIGN.CENTER)
        cx0, cy0 = gx + 0.40, py + 0.56
        cw0, ch0 = sub_w - 0.44, ph - 1.04

        for yt in yticks:
            yy = cy0 + ch0 * (1.0 - yt / ymax)
            add_line(slide, cx0, yy, cx0 + cw0, yy, color=LINE_GRAY, width_pt=0.6)
            add_label(slide, gx, yy - 0.09, 0.36, 0.18, f"{yt:.1f}", font_size=7.8, color=CHARCOAL, align=PP_ALIGN.RIGHT)
        add_label(slide, gx - 0.02, cy0 + ch0 * 0.42, 0.24, 0.18, "ms", font_size=7.8, bold=True, color=CHARCOAL)

        y_bp4 = cy0 + ch0 * (1.0 - bp4_val / ymax)
        add_line(slide, cx0, y_bp4, cx0 + cw0, y_bp4, color=BLUE_INK, width_pt=1.0, dash="dash")

        add_line(slide, cx0, cy0, cx0, cy0 + ch0, color=BLACK, width_pt=1.0)
        add_line(slide, cx0, cy0 + ch0, cx0 + cw0, cy0 + ch0, color=BLACK, width_pt=1.0)

        n = len(cats)
        slot = cw0 / n
        bw = slot * 0.64
        for i, (clbl, col, v50, vp) in enumerate(cats):
            val = v50 if val_idx == 2 else vp
            bh = ch0 * (val / ymax)
            bx = cx0 + i * slot + (slot - bw) * 0.5
            by = cy0 + ch0 - bh
            is_zip = (i == n - 1)
            add_rect(slide, bx, by, bw, bh, "", fill=col, border=BLACK if is_zip else col, border_pt=1.1 if is_zip else 0.5)
            add_label(slide, bx - 0.07, by - 0.18, bw + 0.14, 0.16,
                      f"{val:.3f}",
                      font_size=6.8, bold=is_zip, color=col, align=PP_ALIGN.CENTER, fill=WHITE)
            add_label(slide, bx - 0.10, cy0 + ch0 + 0.04, bw + 0.20, 0.34,
                      clbl, font_size=7.0, bold=is_zip, color=SAGE_INK if is_zip else BLACK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP)

        spd = cats[2][val_idx] / cats[-1][val_idx]
        add_label(slide, cx0 + cw0 - 1.48, cy0 + 0.34, 1.44, 0.20,
                  f"ZipCake: {spd:.2f}x SDPA", font_size=7.8, bold=True, color=SAGE_INK, align=PP_ALIGN.RIGHT, fill=WHITE)

    # ================= PANEL (b): Fixed-VRAM Serving Throughput =================
    px2, py2, pw2, ph2 = 6.60, 0.12, W - 6.60 - 0.14, 3.70
    add_label(slide, px2, py2, pw2, 0.24,
              "(b) Equal-VRAM Serving vs. SDPA (Llama3-8B, Higher Better)",
              font_size=9.7, bold=True, color=BLACK)

    methods = [
        ("2-Pass BP4 (B=42)", TERRA_BAR, "TwoPass_BP4Fast_SDPA"),
        ("Tile-3b (B=45)", OCHRE_INK, "Fused_BP3_Reg"),
        ("4b-BP4 (B=42)", BLUE_BAR, "Fused_BP4_Reg"),
        ("ZipCake (B=45)", SAGE_BAR, "Fused_BP3Head_Reg"),
    ]
    lx0, ly0 = px2 + 0.08, py2 + 0.30
    for idx, (mlbl, mcol, _) in enumerate(methods):
        ci = idx % 2
        ri = idx // 2
        xi = lx0 + ci * 1.62
        yi = ly0 + ri * 0.20
        add_rect(slide, xi, yi + 0.03, 0.13, 0.12, "", fill=mcol, border=BLACK if "ZipCake" in mlbl else mcol, border_pt=0.6)
        add_label(slide, xi + 0.17, yi, 1.42, 0.18, mlbl, font_size=7.7, bold=("ZipCake" in mlbl), color=BLACK)

    add_line(slide, lx0 + 3.30, ly0 + 0.09, lx0 + 3.55, ly0 + 0.09, color=BLACK, width_pt=1.1, dash="dash")
    add_label(slide, lx0 + 3.58, ly0, 1.24, 0.18, "SDPA (B=32)=1.0x", font_size=7.6, bold=True, color=BLACK)

    groups = [
        ("RTX 5090\n8K", "5090_V5.3", "Llama3-8B_8K_B32"),
        ("RTX 5090\n16K", "5090_V5.3", "Llama3-8B_16K_B32"),
        ("PRO 5000\n8K", "PRO5000_V5.3", "Llama3-8B_8K_B32"),
        ("PRO 5000\n16K", "PRO5000_V5.3", "Llama3-8B_16K_B32"),
    ]
    cx2, cy2 = px2 + 0.44, py2 + 0.76
    cw2, ch2 = pw2 - 0.48, ph2 - 1.20
    ymax2 = 1.72
    for yt in [0.0, 0.5, 1.0, 1.5]:
        yy = cy2 + ch2 * (1.0 - yt / ymax2)
        is_one = (abs(yt - 1.0) < 1e-6)
        add_line(slide, cx2, yy, cx2 + cw2, yy,
                 color=BLACK if is_one else LINE_GRAY,
                 width_pt=1.0 if is_one else 0.6,
                 dash="dash" if is_one else None)
        add_label(slide, px2, yy - 0.09, 0.40, 0.18, f"{yt:.1f}x",
                  font_size=7.8, bold=is_one, color=BLACK, align=PP_ALIGN.RIGHT)

    add_line(slide, cx2, cy2, cx2, cy2 + ch2, color=BLACK, width_pt=1.0)
    add_line(slide, cx2, cy2 + ch2, cx2 + cw2, cy2 + ch2, color=BLACK, width_pt=1.0)

    n_grp = len(groups)
    grp_slot = cw2 / n_grp
    pad_in = grp_slot * 0.12
    bar_gap = 0.04
    bw2 = (grp_slot - pad_in - 3 * bar_gap) / len(methods)
    for gi, (glbl, run_k, scen) in enumerate(groups):
        gx0 = cx2 + gi * grp_slot + pad_in * 0.5
        for mi, (_, mcol, meth_k) in enumerate(methods):
            val = get_b3(run_k, scen, meth_k)["layer_vs_sdpa"]
            bh = ch2 * (val / ymax2)
            bx = gx0 + mi * (bw2 + bar_gap)
            by = cy2 + ch2 - bh
            is_zip = (mi == len(methods) - 1)
            add_rect(slide, bx, by, bw2, bh, "", fill=mcol, border=BLACK if is_zip else mcol, border_pt=1.1 if is_zip else 0.5)
            # Slight vertical offset on ZipCake vs neighbor labels so adjacent numbers never kiss
            lbl_y = by - (0.24 if is_zip else 0.16)
            add_rect(slide, bx - 0.02, lbl_y, bw2 + 0.04, 0.15,
                     f"{val:.2f}x", fill=WHITE, border=None, font_size=6.8, bold=is_zip,
                     color=SAGE_INK if is_zip else CHARCOAL, align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
        add_label(slide, gx0 - 0.04, cy2 + ch2 + 0.04, grp_slot - pad_in + 0.08, 0.34,
                  glbl, font_size=8.0, bold=True, color=BLACK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP)


def main():
    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    builders = [
        ("fig1_paradigm_comparison.pptx", 11.6, 3.95, lambda s: build_fig1_on_slide(s)),
        ("fig2_operator_dataflow.pptx", 11.6, 4.40, lambda s: build_fig2_on_slide(s)),
        ("fig3_sram_lifecycle.pptx", 11.6, 3.65, lambda s: build_fig3_on_slide(s)),
        ("fig4_eval_results.pptx", 11.6, 3.95, lambda s: build_fig4_on_slide(s, metrics)),
    ]

    deck = new_prs(11.6, 4.40)
    blank = deck.slide_layouts[6]

    for fname, w, h, fn in builders:
        prs = new_prs(w, h)
        s = prs.slides.add_slide(prs.slide_layouts[6])
        fn(s)
        out_path = os.path.join(SCRIPT_DIR, fname)
        prs.save(out_path)
        print("Saved:", out_path)

        ds = deck.slides.add_slide(blank)
        fn(ds)

    deck_path = os.path.join(SCRIPT_DIR, "zipcake_all_figures.pptx")
    deck.save(deck_path)
    print("Saved combined deck:", deck_path)


if __name__ == "__main__":
    main()

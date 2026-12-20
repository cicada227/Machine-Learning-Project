# -*- coding: utf-8 -*-
"""Assemble 项目报告_草稿.docx from real results and the report content module.

Run with the DSH bundled Python (has python-docx):
  python scripts/build_project_report.py
All experimental numbers come from results/results.json via project_report_content.
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_report_content as C  # noqa: E402
from build_reading_report import (  # noqa: E402
    add_bottom_border, add_page_field, add_rich_text, set_cell_bottom_border,
    set_cell_margins, set_no_borders, set_run, set_three_line_borders, style_font,
)


ROOT = Path(__file__).resolve().parent.parent
OUT_DOCX = ROOT / "项目报告_草稿.docx"

NAVY = RGBColor(0x17, 0x32, 0x4D)
SLATE = RGBColor(0x47, 0x55, 0x69)
GREY = RGBColor(0x64, 0x74, 0x8B)
BLACK = RGBColor(0x11, 0x18, 0x27)
TEAL = RGBColor(0x0C, 0x85, 0x78)
AMBER = RGBColor(0xB8, 0x76, 0x0F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

CN_BODY = "宋体"
CN_HEAD = "黑体"
LATIN_BODY = "Times New Roman"
LATIN_MATH = "Cambria Math"


def shade_paragraph(paragraph, fill, left_color=None, sz="20"):
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)
    if left_color:
        pbdr = OxmlElement("w:pBdr")
        left = OxmlElement("w:left")
        left.set(qn("w:val"), "single")
        left.set(qn("w:sz"), sz)
        left.set(qn("w:space"), "8")
        left.set(qn("w:color"), left_color)
        pbdr.append(left)
        ppr.append(pbdr)


def build_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.3)
    sec.bottom_margin = Cm(2.2)
    sec.left_margin = Cm(2.65)
    sec.right_margin = Cm(2.65)
    sec.header_distance = Cm(1.05)
    sec.footer_distance = Cm(1.0)
    cw = (sec.page_width - sec.left_margin - sec.right_margin) / Cm(1)

    styles = doc.styles
    normal = styles["Normal"]
    style_font(normal, size=10.5, color=BLACK)
    nf = normal.paragraph_format
    nf.first_line_indent = Pt(21)
    nf.line_spacing = 1.43
    nf.space_before = Pt(0)
    nf.space_after = Pt(0)
    nf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    nf.widow_control = True
    h1 = styles["Heading 1"]
    style_font(h1, latin=LATIN_BODY, east=CN_HEAD, size=15.0, bold=True, color=NAVY)
    h1.paragraph_format.space_before = Pt(15)
    h1.paragraph_format.space_after = Pt(7)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.line_spacing = 1.15
    h2 = styles["Heading 2"]
    style_font(h2, latin=LATIN_BODY, east=CN_HEAD, size=11.9, bold=True, color=NAVY)
    h2.paragraph_format.space_before = Pt(9.5)
    h2.paragraph_format.space_after = Pt(3.5)
    h2.paragraph_format.keep_with_next = True
    h2.paragraph_format.line_spacing = 1.15
    for name in ("Header", "Footer"):
        st = styles[name]
        style_font(st, size=8.5, color=GREY)
        st.paragraph_format.first_line_indent = Pt(0)
        st.paragraph_format.tab_stops.clear_all()

    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hp.paragraph_format.first_line_indent = Pt(0)
    hp.paragraph_format.tab_stops.clear_all()
    hp.paragraph_format.tab_stops.add_tab_stop(Cm(cw), WD_TAB_ALIGNMENT.RIGHT)
    r = hp.add_run("机器学习课程项目报告")
    set_run(r, size=8.5, color=GREY)
    r = hp.add_run("\tRandom Forests  ·  digits 小样本复现")
    set_run(r, size=8.5, color=GREY)
    add_bottom_border(hp, color="94A3B8", size="4", space="3")
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.first_line_indent = Pt(0)
    add_page_field(fp)

    # --- Cover -------------------------------------------------------------
    tag = doc.add_paragraph()
    tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tag.paragraph_format.first_line_indent = Pt(0)
    tag.paragraph_format.space_before = Pt(26)
    tag.paragraph_format.space_after = Pt(16)
    r = tag.add_run(C.COURSE_TAG)
    set_run(r, east=CN_HEAD, size=10.0, color=TEAL, bold=True)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.first_line_indent = Pt(0)
    title.paragraph_format.space_before = Pt(4)
    title.paragraph_format.space_after = Pt(8)
    title.paragraph_format.line_spacing = 1.16
    r = title.add_run(C.TITLE)
    set_run(r, east=CN_HEAD, size=21.5, color=NAVY, bold=True)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.first_line_indent = Pt(0)
    subtitle.paragraph_format.space_before = Pt(0)
    subtitle.paragraph_format.space_after = Pt(25)
    r = subtitle.add_run(C.SUBTITLE)
    set_run(r, size=12.3, color=SLATE)

    for i, (label, value) in enumerate(C.COVER_FIELDS):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3.2)
        p.paragraph_format.line_spacing = 1.16
        r = p.add_run(f"{label}：")
        set_run(r, size=10.4 if label not in ("项目题目", "GitHub 链接") else 9.5, color=NAVY, bold=True)
        r = p.add_run(value)
        set_run(r, size=10.4 if label not in ("项目题目", "GitHub 链接") else 9.5, color=BLACK if label != "GitHub 链接" else SLATE)
        if i == len(C.COVER_FIELDS) - 1:
            add_bottom_border(p, color="17324D", size="6", space="7")

    gap = doc.add_paragraph()
    gap.paragraph_format.space_after = Pt(0)
    gap.paragraph_format.line_spacing = 1.0

    callout = doc.add_paragraph(style="Normal")
    callout.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    callout.paragraph_format.first_line_indent = Pt(0)
    callout.paragraph_format.left_indent = Pt(10)
    callout.paragraph_format.right_indent = Pt(10)
    callout.paragraph_format.space_before = Pt(8)
    callout.paragraph_format.space_after = Pt(6)
    callout.paragraph_format.line_spacing = 1.36
    shade_paragraph(callout, "FFF5DE", left_color="D5901E", sz="22")
    txt = C.STARTER_NOTE.replace("项目起点说明：", "**项目起点说明：**", 1)
    add_rich_text(callout, txt, size=9.45, color=BLACK)
    doc.add_page_break()

    # --- Abstract page -----------------------------------------------------
    ah = doc.add_paragraph()
    ah.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ah.paragraph_format.first_line_indent = Pt(0)
    ah.paragraph_format.space_before = Pt(10)
    ah.paragraph_format.space_after = Pt(10)
    ah.paragraph_format.keep_with_next = True
    r = ah.add_run("摘　要")
    set_run(r, east=CN_HEAD, size=16, color=NAVY, bold=True)
    ap = doc.add_paragraph(style="Normal")
    ap.paragraph_format.line_spacing = 1.54
    ap.paragraph_format.space_after = Pt(4)
    r = ap.add_run(C.ABSTRACT)
    set_run(r, size=10.55, color=BLACK)
    kp = doc.add_paragraph(style="Normal")
    kp.paragraph_format.first_line_indent = Pt(0)
    kp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    kp.paragraph_format.space_before = Pt(10)
    kp.paragraph_format.space_after = Pt(8)
    kp.paragraph_format.line_spacing = 1.35
    r = kp.add_run("关键词：")
    set_run(r, size=10.3, color=NAVY, bold=True)
    r = kp.add_run(C.KEYWORDS)
    set_run(r, size=10.3, color=BLACK)
    # A compact finding strip on the abstract page; numbers are generated from results.
    st = doc.add_paragraph(style="Normal")
    st.paragraph_format.first_line_indent = Pt(0)
    st.paragraph_format.left_indent = Pt(8)
    st.paragraph_format.right_indent = Pt(8)
    st.paragraph_format.space_before = Pt(10)
    st.paragraph_format.line_spacing = 1.38
    shade_paragraph(st, "EAF2FA", left_color="3B6E9A", sz="18")
    snapshot = (
        f"**一眼看结果：** digits 上随机森林平均准确率 {C.D['RandomForest']['accuracy']['mean']*100:.4f}%、"
        f"ROC-AUC {C.D['RandomForest']['roc_auc']['mean']*100:.4f}%，与 RBF-SVM 同处第一梯队；单树→Bagging→随机森林的准确率为 "
        f"{C.D['DecisionTree']['accuracy']['mean']*100:.4f}%→{C.D['Bagging']['accuracy']['mean']*100:.4f}%→{C.D['RandomForest']['accuracy']['mean']*100:.4f}%；"
        f"追加 32 个噪声特征后为 {C.AN['accuracy']['mean']*100:.4f}%。以上均为本项目真实自测，详细数值与边界见第4、5章及 results/results.json。"
    )
    add_rich_text(st, snapshot, size=9.25, color=BLACK)
    doc.add_page_break()

    # --- Body --------------------------------------------------------------
    for block in C.BLOCKS:
        kind = block["kind"]
        if kind == "h1":
            p = doc.add_paragraph(style="Heading 1")
            p.paragraph_format.first_line_indent = Pt(0)
            if block["text"] == "参考文献":
                p.paragraph_format.page_break_before = True
            r = p.add_run(block["text"])
            set_run(r, east=CN_HEAD, size=15.0, bold=True, color=NAVY)
        elif kind == "h2":
            p = doc.add_paragraph(style="Heading 2")
            p.paragraph_format.first_line_indent = Pt(0)
            r = p.add_run(block["text"])
            set_run(r, east=CN_HEAD, size=11.9, bold=True, color=NAVY)
        elif kind == "p":
            p = doc.add_paragraph(style="Normal")
            if block["text"].startswith("操作系统 ") or block["text"].startswith("**复现命令"):
                # Long technical tokens otherwise stretch badly under full justification.
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_rich_text(p, block["text"].replace("`", ""), size=10.5, color=BLACK)
        elif kind == "bullet":
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Pt(-12)
            p.paragraph_format.left_indent = Pt(22)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.34
            r = p.add_run("• ")
            set_run(r, size=10.3, color=TEAL, bold=True)
            add_rich_text(p, block["text"].replace("`", ""), size=9.75, color=BLACK)
        elif kind == "eq":
            t = doc.add_table(rows=1, cols=2)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            set_no_borders(t)
            tblpr = t._tbl.tblPr
            layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblpr.append(layout)
            widths = [cw - 1.3, 1.3]
            for i, w in enumerate(widths): t.columns[i].width = Cm(w)
            trpr = t.rows[0]._tr.get_or_add_trPr(); trpr.append(OxmlElement("w:cantSplit"))
            for ci, value in enumerate((block["text"], block["num"])):
                cell = t.cell(0, ci); cell.width = Cm(widths[ci]); cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(cell, top=38, start=25, bottom=38, end=25)
                cp = cell.paragraphs[0]
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                cp.paragraph_format.first_line_indent = Pt(0)
                cp.paragraph_format.space_before = Pt(0); cp.paragraph_format.space_after = Pt(0)
                cp.paragraph_format.line_spacing = 1.1
                r = cp.add_run(value)
                set_run(r, latin=LATIN_MATH, east=CN_BODY, size=(block.get("size", 9.9) if ci == 0 else 9.4), color=BLACK)
        elif kind == "note":
            p = doc.add_paragraph(style="Normal")
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.left_indent = Pt(10); p.paragraph_format.right_indent = Pt(10)
            p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.25
            shade_paragraph(p, "F1F5F9", left_color="64748B", sz="16")
            r = p.add_run(block["text"].replace("`", ""))
            set_run(r, size=8.7, color=SLATE)
        elif kind == "figure":
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = True
            run = p.add_run()
            run.add_picture(str(ROOT / block["path"]), width=Cm(block["width_cm"]))
            cap = doc.add_paragraph(style="Normal")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.first_line_indent = Pt(0)
            cap.paragraph_format.space_before = Pt(1)
            cap.paragraph_format.space_after = Pt(6)
            cap.paragraph_format.line_spacing = 1.17
            r = cap.add_run(block["caption"])
            set_run(r, size=8.9, color=NAVY)
        elif kind == "table":
            rows = block["rows"]; nr, nc = len(rows), len(rows[0])
            t = doc.add_table(rows=nr, cols=nc)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            set_three_line_borders(t)
            tblpr = t._tbl.tblPr
            layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblpr.append(layout)
            for i, w in enumerate(block["widths"]): t.columns[i].width = Cm(w)
            hdr_rows = block.get("header_rows", 1)
            for ri, row in enumerate(rows):
                trpr = t.rows[ri]._tr.get_or_add_trPr(); trpr.append(OxmlElement("w:cantSplit"))
                if ri < hdr_rows: trpr.append(OxmlElement("w:tblHeader"))
                for ci, text in enumerate(row):
                    cell = t.cell(ri, ci); cell.width = Cm(block["widths"][ci])
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    set_cell_margins(cell, top=35, start=62, bottom=35, end=62)
                    cp = cell.paragraphs[0]
                    align = block["aligns"][ci] if block.get("aligns") else ("left" if ci == 0 else "center")
                    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if align == "left" else WD_ALIGN_PARAGRAPH.CENTER
                    cp.paragraph_format.first_line_indent = Pt(0)
                    cp.paragraph_format.space_before = Pt(0); cp.paragraph_format.space_after = Pt(0)
                    cp.paragraph_format.line_spacing = 1.04
                    cp.paragraph_format.keep_with_next = True
                    lines = str(text).split("\n")
                    for li, line in enumerate(lines):
                        r = cp.add_run(line)
                        set_run(r, size=block["font_size"], bold=(ri < hdr_rows), color=BLACK)
                        if li < len(lines) - 1: r.add_break()
                    if ri == hdr_rows - 1:
                        set_cell_bottom_border(cell, color="17324D", sz="6")
            cap = doc.add_paragraph(style="Normal")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.first_line_indent = Pt(0)
            cap.paragraph_format.space_before = Pt(3); cap.paragraph_format.space_after = Pt(1)
            cap.paragraph_format.line_spacing = 1.16
            cap.paragraph_format.keep_with_next = bool(block.get("source"))
            r = cap.add_run(block["caption"])
            set_run(r, size=9.0, color=NAVY)
            if block.get("source"):
                src = doc.add_paragraph(style="Normal")
                src.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                src.paragraph_format.first_line_indent = Pt(0)
                src.paragraph_format.space_before = Pt(0); src.paragraph_format.space_after = Pt(6.5)
                src.paragraph_format.line_spacing = 1.14
                r = src.add_run(block["source"])
                set_run(r, size=8.15, color=GREY)
        else:
            raise ValueError(kind)

    # References are added after the "参考文献" heading emitted by content.
    for i, ref in enumerate(C.REFERENCES, 1):
        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Pt(-21)
        p.paragraph_format.left_indent = Pt(21)
        p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.24
        r = p.add_run(f"[{i}]  "); set_run(r, size=9.3, bold=True, color=NAVY)
        r = p.add_run(ref); set_run(r, size=9.3, color=BLACK)

    props = doc.core_properties
    props.title = C.TITLE + C.SUBTITLE
    props.subject = "机器学习课程作业二：随机森林digits/breast_cancer真实CPU实验项目报告初稿"
    props.author = ""
    props.last_modified_by = ""
    props.keywords = C.KEYWORDS
    props.comments = "All numeric results are read from results/results.json, generated by scripts/run_project_experiments.py; personal info and GitHub are placeholders."
    return doc


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    doc = build_document()
    doc.save(OUT_DOCX)
    print("WROTE", OUT_DOCX, OUT_DOCX.stat().st_size, "bytes")
    print("paragraphs", len(doc.paragraphs), "tables", len(doc.tables), "inline_shapes", len(doc.inline_shapes))
    print("content tables", sum(1 for t in doc.tables if len(t.columns) > 2), "equation layout tables", sum(1 for t in doc.tables if len(t.columns) == 2))
    print("path check", OUT_DOCX.exists())


if __name__ == "__main__":
    main()

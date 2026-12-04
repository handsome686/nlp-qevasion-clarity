# -*- coding: utf-8 -*-
"""把结果文件拼成《自然语言处理》期末大作业（深圳大学考试答题纸格式）。"""
import json
import os
import shutil

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import common as C

ROOT = C.ROOT
RES, FIG, WORK = C.RES, C.FIG, os.path.join(ROOT, "work")
OUT = os.path.join(ROOT, "2025150283_陈彬_自然语言处理大作业.docx")

TITLE = "回避的层级与边界：QEvasion 上的清晰度分类与跨场景迁移分析"
GITHUB = "https://github.com/chenbin-szu/nlp-qevasion-clarity"

# ---------------------------------------------------------------- 读结果
def j(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


EDA = j("eda.json")
MAJ_D, MAJ_T = j("metrics_majority_dev.json"), j("metrics_majority_test.json")
TF_D, TF_T = j("metrics_tfidf_dev.json"), j("metrics_tfidf_test.json")
BT_D, BT_T = j("metrics_bert_clarity_dev.json"), j("metrics_bert_clarity_test.json")
TR_TF = j("summary_transfer_tfidf.json")
TR_BT = j("summary_transfer_bert.json")
EXT = j("summary_extension.json")
ERR = j("error_cases.json")
LEAK = j("leakage.json")
TRAIN_CFG = j("train_config.json")

CL = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
CN = {"Clear Reply": "明确回答", "Ambivalent": "模棱两可", "Clear Non-Reply": "明确不回答"}


def f4(x):
    return "%.4f" % x


def pct(x, nd=1):
    return ("%." + str(nd) + "f%%") % (x * 100)


# ---------------------------------------------------------------- 版式
def set_run(run, size=12, bold=False, font="宋体", color=None):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    if color:
        run.font.color.rgb = color


def para(doc, text="", size=12, bold=False, font="宋体", first_indent=True,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, line=1.3, keep=False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if first_indent:
        pf.first_line_indent = Pt(size * 2)
    if keep:
        pf.keep_with_next = True
    if text:
        r = p.add_run(text)
        set_run(r, size, bold, font)
    return p


def h1(doc, text):
    p = para(doc, text, size=14, bold=True, font="黑体", first_indent=False,
             align=WD_ALIGN_PARAGRAPH.LEFT, before=12, after=6, keep=True)
    return p


def h2(doc, text):
    return para(doc, text, size=12, bold=True, font="黑体", first_indent=False,
                align=WD_ALIGN_PARAGRAPH.LEFT, before=8, after=4, keep=True)


def add_hyperlink(paragraph, url, text, size=11, font="Times New Roman"):
    """在段落末尾插一个真正可点的外链（python-docx 没有现成 API，手写 w:hyperlink）。"""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")

    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), font)
    rFonts.set(qn("w:hAnsi"), font)
    rPr.append(rFonts)

    for tag in ("w:sz", "w:szCs"):
        el = OxmlElement(tag)
        el.set(qn("w:val"), str(int(size * 2)))
        rPr.append(el)

    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rPr.append(color)

    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)

    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    hl.append(run)
    paragraph._p.append(hl)
    return hl


def fig(doc, path, caption, width=14.2):
    """图与图题放进同一段落，避免分页拆开。"""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_together = True
    p.add_run().add_picture(path, width=Cm(width))
    p.add_run().add_break(WD_BREAK.LINE)
    r = p.add_run(caption)
    set_run(r, 10.5, False, "宋体")
    return p


def _borders(table, none=False):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), "none")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)


def _fixed_layout(table, widths_cm):
    tbl = table._tbl
    tblPr = tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    grid = tbl.tblGrid
    for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
        if i < len(widths_cm):
            gc.set(qn("w:w"), str(int(widths_cm[i] * 567)))
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            if i < len(widths_cm):
                cell.width = Cm(widths_cm[i])
                tcW = cell._tc.get_or_add_tcPr().find(qn("w:tcW"))
                if tcW is None:
                    tcW = OxmlElement("w:tcW")
                    cell._tc.get_or_add_tcPr().append(tcW)
                tcW.set(qn("w:w"), str(int(widths_cm[i] * 567)))
                tcW.set(qn("w:type"), "dxa")


def table(doc, caption, header, rows, widths, font_size=9, align_center=True):
    """三线表：表题作为表格第一行（合并单元格），保证题表不分离。"""
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(2)
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 1.0

    ncol = len(header)
    t = doc.add_table(rows=2 + len(rows), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    _fixed_layout(t, widths)
    _borders(t, none=True)

    # 表题行
    cap_cell = t.cell(0, 0).merge(t.cell(0, ncol - 1))
    cap_cell.text = ""
    p0 = cap_cell.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(3)
    p0.paragraph_format.line_spacing = 1.0
    p0.paragraph_format.keep_with_next = True
    r = p0.add_run(caption)
    set_run(r, 10.5, False, "宋体")

    # 表头行
    for i, h in enumerate(header):
        cell = t.rows[1].cells[i]
        cell.text = ""
        p0 = cell.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.space_before = Pt(2)
        p0.paragraph_format.space_after = Pt(2)
        p0.paragraph_format.line_spacing = 1.0
        r = p0.add_run(str(h))
        set_run(r, font_size, True, "宋体")
        p0.paragraph_format.keep_with_next = True
        _cell_border(cell, top=True, bottom=True)

    for ri, row in enumerate(rows):
        tr = t.rows[ri + 2]
        trPr = tr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for ci, v in enumerate(row):
            cell = tr.cells[ci]
            cell.text = ""
            p0 = cell.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.CENTER if (align_center and ci > 0) else WD_ALIGN_PARAGRAPH.LEFT
            p0.paragraph_format.space_before = Pt(1.5)
            p0.paragraph_format.space_after = Pt(1.5)
            p0.paragraph_format.line_spacing = 1.0
            r = p0.add_run(str(v))
            set_run(r, font_size, False, "宋体")
            if ri == len(rows) - 1:
                _cell_border(cell, top=False, bottom=True)
            else:
                p0.paragraph_format.keep_with_next = True

    sp2 = doc.add_paragraph()
    sp2.paragraph_format.space_before = Pt(0)
    sp2.paragraph_format.space_after = Pt(0)
    sp2.paragraph_format.line_spacing = 1.0
    r = sp2.add_run("")
    set_run(r, 6, False, "宋体")
    return t


def _cell_border(cell, top=False, bottom=False):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge, on, sz in (("top", top, "12"), ("bottom", bottom, "8")):
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), "single" if on else "none")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tcPr.append(borders)


def _cell_bottom_border(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    el = OxmlElement("w:bottom")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), "8")
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "000000")
    borders.append(el)
    tcPr.append(borders)


# ---------------------------------------------------------------- 填表头
def fill_header(doc):
    t = doc.tables[0]
    row = t.rows[1]
    cells = row.cells
    for label, value, fs in [("学号", "2025150283", 8.5), ("姓名", "陈彬", 10.5),
                             ("专业年级", "计算机科学与技术 2025级", 9.0)]:
        for i, c in enumerate(cells):
            if c.text.strip() == label:
                _set_cell(cells[i + 1], value, fs)
                break
    row4 = t.rows[4].cells
    for i, c in enumerate(row4):
        if c.text.strip() == "自拟题目":
            _set_cell(c, TITLE)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
            break


def _set_cell(cell, text, size=10.5):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    set_run(r, size, False, "宋体")


def clear_placeholders(doc):
    """删掉模板里的占位段落与 1x1 空表格（后者会多出一整页空白）。"""
    body = doc.element.body
    keep_tables = []
    for child in list(body.iterchildren()):
        tag = child.tag.split("}")[1]
        if tag == "tbl":
            t = docx.table.Table(child, doc)
            if len(t.rows) == 1 and len(t.columns) == 1:
                body.remove(child)
                continue
    for p in list(doc.paragraphs):
        if p.text.strip() in ("背景介绍包括", "相关工作的优缺点总结", "提出的模型方法的解读",
                              "实验结果展示", "将实现的代码和结果上传到Github", "参考文献"):
            p._element.getparent().remove(p._element)
    # 保留表头表格之后的所有空段落删除
    paras = doc.paragraphs
    for p in paras:
        if not p.text.strip() and not p._element.findall(qn("w:r")):
            p._element.getparent().remove(p._element)

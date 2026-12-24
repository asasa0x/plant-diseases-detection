"""
PlantGuard AI — Shared python-docx Styling, XML, Table, Code & TOC Helpers
Produces clean academic styling matching the Govt. Ambala Muslim Graduate College
FYP documentation format with PlantGuard AI forest-green / slate-navy accents.
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

# Color Palette
HEX_PRIMARY = "14532D"      # Deep Forest Green
HEX_SECONDARY = "1E3A5F"    # Academic Slate Navy
HEX_ACCENT = "15803D"       # Emerald Green
HEX_ZEBRA = "F0FDF4"        # Subtle Mint Zebra Row
HEX_CALLOUT_BG = "F8FAFC"   # Light Slate Background
HEX_CODE_BG = "F1F5F9"      # Code Block Fill
HEX_BORDER = "CBD5E1"       # Crisp Light Border
HEX_CRIT_ROW = "FEF2F2"     # Soft Red for Critical Path rows
HEX_WARN_BG = "FFFBEB"      # Soft Amber Callout

RGB_PRIMARY = RGBColor(0x14, 0x53, 0x2D)
RGB_SECONDARY = RGBColor(0x1E, 0x3A, 0x5F)
RGB_BODY = RGBColor(0x1E, 0x29, 0x3B)
RGB_MUTED = RGBColor(0x47, 0x55, 0x69)
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RGB_CRIMSON = RGBColor(0xB9, 0x1C, 0x1C)


def configure_document():
    doc = docx.Document()

    # Standard Letter / Academic margins (1 inch)
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(0.9)
        sec.bottom_margin = Inches(0.9)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(0.95)
        sec.different_first_page_header_footer = True

    # Base Normal style — Uniform 12 pt Calibri academic thesis typography (1.5 line spacing)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGB_BODY
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Heading 1 — Chapter Titles (Uniform 16 pt Bold)
    h1 = doc.styles["Heading 1"]
    h1.font.name = "Calibri"
    h1.font.size = Pt(16)
    h1.font.bold = True
    h1.font.color.rgb = RGB_PRIMARY
    h1.paragraph_format.space_before = Pt(6)
    h1.paragraph_format.space_after = Pt(10)
    h1.paragraph_format.keep_with_next = True

    # Heading 2 — Major Sections (Uniform 14 pt Bold)
    h2 = doc.styles["Heading 2"]
    h2.font.name = "Calibri"
    h2.font.size = Pt(14)
    h2.font.bold = True
    h2.font.color.rgb = RGB_SECONDARY
    h2.paragraph_format.space_before = Pt(14)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.keep_with_next = True

    # Heading 3 — Subsections (Uniform 12 pt Bold)
    h3 = doc.styles["Heading 3"]
    h3.font.name = "Calibri"
    h3.font.size = Pt(12)
    h3.font.bold = True
    h3.font.color.rgb = RGB_PRIMARY
    h3.paragraph_format.space_before = Pt(10)
    h3.paragraph_format.space_after = Pt(5)
    h3.paragraph_format.keep_with_next = True

    # Enable auto-update fields on open in Microsoft Word so dynamic TOC updates automatically
    settings = doc.settings.element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)

    # Configure Running Header & Footer (suppressed on Cover Page via different_first_page)
    sec = doc.sections[0]
    hdr = sec.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run("PlantGuard AI — Final Year Project Documentation")
    hrun.font.name = "Calibri"
    hrun.font.size = Pt(10)
    hrun.font.italic = True
    hrun.font.color.rgb = RGB_MUTED
    set_paragraph_bottom_border(hp, HEX_PRIMARY, sz="6")

    ftr = sec.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("Page ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(10)
    r1.font.color.rgb = RGB_MUTED
    add_field(fp, "PAGE")
    set_paragraph_top_border(fp, HEX_BORDER, sz="4")

    return doc


def set_paragraph_bottom_border(paragraph, color_hex, sz="8"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def set_paragraph_top_border(paragraph, color_hex, sz="6"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:top w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def add_field(paragraph, field_text):
    run = paragraph.add_run()
    run.font.name = "Calibri"
    run.font.size = Pt(10)
    run.font.color.rgb = RGB_MUTED
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = f" {field_text} "
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_toc_placeholder(doc):
    """Inserts a marker paragraph later replaced with the populated hyperlinked TOC."""
    p = doc.add_paragraph("__TOC_INSERT_MARKER__")
    p.paragraph_format.space_after = Pt(0)
    return p


def _wrap_paragraph_with_bookmark(paragraph, bm_id, bm_name):
    """Wraps a paragraph's runs with OOXML <w:bookmarkStart> and <w:bookmarkEnd>."""
    p_el = paragraph._p
    bm_start = OxmlElement("w:bookmarkStart")
    bm_start.set(qn("w:id"), str(bm_id))
    bm_start.set(qn("w:name"), bm_name)
    bm_end = OxmlElement("w:bookmarkEnd")
    bm_end.set(qn("w:id"), str(bm_id))

    pPr = p_el.find(qn("w:pPr"))
    if pPr is not None:
        insert_idx = list(p_el).index(pPr) + 1
    else:
        insert_idx = 0
    p_el.insert(insert_idx, bm_start)
    p_el.append(bm_end)


def _make_toc_hyperlink_p(title_text, bm_name, est_page, level):
    """
    Constructs a strict-OOXML paragraph containing a clickable <w:hyperlink w:anchor=...>
    with a right-aligned dot-leader tab stop and live Word PAGEREF field.
    Tab stop is set at 9040 twips (6.28 in), leaving a generous 392-twip (0.27 in)
    safety margin inside US Letter (9432 twips) and also fitting inside A4 (9098 twips)
    so Microsoft Word NEVER wraps a page number onto a second line.
    """
    if level == 1:
        size_hp = "22"      # Uniform 11 pt Bold
        color_hex = HEX_PRIMARY
        bold_xml = "<w:b/>"
        indent_tw = "0"
        sp_before, sp_after = "120", "40"
    elif level == 2:
        size_hp = "22"      # Uniform 11 pt Bold
        color_hex = HEX_SECONDARY
        bold_xml = "<w:b/>"
        indent_tw = "240"   # ~0.17 in
        sp_before, sp_after = "40", "20"
    else:
        size_hp = "22"      # Uniform 11 pt Regular
        color_hex = "1E293B"
        bold_xml = ""
        indent_tw = "460"   # ~0.32 in
        sp_before, sp_after = "15", "15"

    rpr_text = (
        f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>'
        f'{bold_xml}<w:color w:val="{color_hex}"/><w:sz w:val="{size_hp}"/><w:szCs w:val="{size_hp}"/></w:rPr>'
    )
    rpr_pg = (
        f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>'
        f'{bold_xml}<w:color w:val="{color_hex}"/><w:sz w:val="{size_hp}"/><w:szCs w:val="{size_hp}"/></w:rPr>'
    )

    from xml.sax.saxutils import escape as xml_escape
    safe_title = xml_escape(title_text.strip())

    # Exact CT_PPr order: tabs -> spacing -> ind -> jc
    # Right tab stop at 9040 twips = 6.278 in (safe 392-twip right buffer inside 9432-twip Letter
    # text width and also safely within 9098-twip A4 width so page numbers never wrap).
    xml_str = (
        f'<w:p {nsdecls("w")}>'
        f'  <w:pPr>'
        f'    <w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9040"/></w:tabs>'
        f'    <w:spacing w:before="{sp_before}" w:after="{sp_after}" w:line="240" w:lineRule="auto"/>'
        f'    <w:ind w:left="{indent_tw}" w:right="0"/>'
        f'    <w:jc w:val="left"/>'
        f'  </w:pPr>'
        f'  <w:hyperlink w:anchor="{bm_name}" w:history="1">'
        f'    <w:r>{rpr_text}<w:t xml:space="preserve">{safe_title} </w:t></w:r>'
        f'    <w:r>{rpr_pg}<w:tab/></w:r>'
        f'    <w:r>{rpr_pg}<w:fldChar w:fldCharType="begin"/></w:r>'
        f'    <w:r>{rpr_pg}<w:instrText xml:space="preserve"> PAGEREF {bm_name} \\h </w:instrText></w:r>'
        f'    <w:r>{rpr_pg}<w:fldChar w:fldCharType="separate"/></w:r>'
        f'    <w:r>{rpr_pg}<w:t>{est_page}</w:t></w:r>'
        f'    <w:r>{rpr_pg}<w:fldChar w:fldCharType="end"/></w:r>'
        f'  </w:hyperlink>'
        f'</w:p>'
    )
    return parse_xml(xml_str)


def populate_hyperlinked_toc(doc):
    """
    Bookmarks every Chapter 1-7 Heading 1/2/3 in the document and replaces the
    __TOC_INSERT_MARKER__ paragraph with clickable dot-leader hyperlinked TOC entries
    backed by live Word PAGEREF fields.
    """
    marker_p = None
    for p in doc.paragraphs:
        if p.text.strip() == "__TOC_INSERT_MARKER__":
            marker_p = p
            break
    if marker_p is None:
        raise RuntimeError("__TOC_INSERT_MARKER__ not found in document!")

    # Collect all Chapter 1..7 headings (starting from first Heading 1)
    entries = []
    started = False
    bm_id = 100
    # Realistic rendered page height model calibrated for 12 pt (1.5 line spacing) prose,
    # 10.5 pt tables (1.20 spacing + real w:tcW column widths), 16/14/12 pt headings, and
    # embedded figures on US Letter (usable height ~9.2 in; Word refreshes exact pages on Ctrl+A -> F9).
    import math
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    D = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
    USABLE_H = 9.20

    def _real_text(el):
        return "".join((t.text or "") for t in el.findall(".//" + W + "t"))

    est_pg = 12
    h_acc = 0.0

    para_map = {p._p: p for p in doc.paragraphs}
    for ch in doc.element.body:
        tag = ch.tag.split("}")[1]
        if tag == "p":
            p_obj = para_map.get(ch)
            st_name = p_obj.style.name if (p_obj is not None and p_obj.style is not None) else ""
            if not started:
                if st_name == "Heading 1":
                    started = True
                else:
                    continue
            else:
                for br in ch.findall(".//" + W + "br"):
                    if br.attrib.get(W + "type") == "page":
                        est_pg += 1
                        h_acc = 0.0

            txt = _real_text(ch).strip()
            if st_name in ("Heading 1", "Heading 2", "Heading 3") and txt:
                lvl = int(st_name.split()[-1])
                bm_id += 1
                bm_name = f"_Toc_PG_{bm_id}"
                _wrap_paragraph_with_bookmark(p_obj, bm_id, bm_name)
                entries.append((txt, bm_name, est_pg, lvl))
                h_acc += {1: 0.48, 2: 0.44, 3: 0.34}[lvl]
                continue

            ext = ch.find(".//" + D + "extent")
            if ext is not None:
                img_h = int(ext.attrib.get("cy", 0)) / 914400.0 + 0.25
                if h_acc + img_h > USABLE_H and h_acc > 0.3:
                    est_pg += 1
                    h_acc = img_h
                else:
                    h_acc += img_h
            elif txt:
                lines = max(1, math.ceil(len(txt) / 84.0))
                h_acc += lines * 0.250 + 0.097
        elif tag == "tbl" and started:
            rows = ch.findall(W + "tr")
            for r in rows:
                cells = r.findall(W + "tc")
                max_cell_lines = 1
                for c in cells:
                    tcW = c.find(".//" + W + "tcW")
                    w_in = int(tcW.attrib.get(W + "w", 1440)) / 1440.0 if tcW is not None else 1.5
                    inner_w = max(0.35, w_in - 0.14)
                    cpl = max(5.0, inner_w * 13.8)
                    ct = _real_text(c).strip()
                    clines = sum(max(1, math.ceil(len(seg) / cpl)) for seg in (ct.split("\n") if ct else [""]))
                    if clines > max_cell_lines:
                        max_cell_lines = clines
                row_h = max(0.29, max_cell_lines * 0.180 + 0.095)
                if h_acc + row_h > USABLE_H:
                    est_pg += 1
                    h_acc = row_h
                else:
                    h_acc += row_h
            h_acc += 0.14
        while h_acc >= USABLE_H:
            est_pg += 1
            h_acc -= USABLE_H

    # Replace marker paragraph with all clickable hyperlinked TOC entries
    marker_el = marker_p._p
    parent = marker_el.getparent()
    idx = list(parent).index(marker_el)
    parent.remove(marker_el)
    for offset, (title_text, bm_name, pg_num, lvl) in enumerate(entries):
        toc_p = _make_toc_hyperlink_p(title_text, bm_name, pg_num, lvl)
        parent.insert(idx + offset, toc_p)

    return len(entries)


def add_chapter(doc, title, page_break=True):
    if page_break:
        doc.add_page_break()
    p = doc.add_heading(title, level=1)
    set_paragraph_bottom_border(p, HEX_PRIMARY, sz="12")
    return p


def add_h2(doc, title):
    return doc.add_heading(title, level=2)


def add_h3(doc, title):
    return doc.add_heading(title, level=3)


def add_para(doc, text, bold_prefix=None, italic=False, space_after=7, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.5
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(12)
        rb.font.color.rgb = RGB_BODY
    if text:
        r = p.add_run(text)
        r.italic = italic
        r.font.name = "Calibri"
        r.font.size = Pt(12)
        r.font.color.rgb = RGB_BODY
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.40
        if isinstance(item, tuple):
            rb = p.add_run(item[0])
            rb.bold = True
            rb.font.name = "Calibri"
            rb.font.size = Pt(12)
            r = p.add_run(item[1])
            r.font.name = "Calibri"
            r.font.size = Pt(12)
        else:
            r = p.add_run(item)
            r.font.name = "Calibri"
            r.font.size = Pt(12)


def add_callout(doc, title, body, bg_hex=HEX_ZEBRA, border_hex=HEX_PRIMARY):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.5)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'</w:tcBorders>'
    ))
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_hex}"/>'))
    set_cell_margins(cell, top=90, bottom=90, left=140, right=120)
    set_row_cant_split(tbl.rows[0])

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.35
    rt = p.add_run(title + "\n")
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(12)
    rt.font.color.rgb = RGB_PRIMARY if border_hex == HEX_PRIMARY else RGB_SECONDARY
    rb = p.add_run(body)
    rb.font.name = "Calibri"
    rb.font.size = Pt(12)
    rb.font.color.rgb = RGB_BODY
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def set_cell_margins(cell, top=70, bottom=70, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_styled_table(doc, headers, rows, col_widths=None, caption=None, header_hex=HEX_PRIMARY,
                     font_size=10.5, highlight_rows=None, center_cols=None):
    """
    Renders a polished academic table with uniform 10.5 pt Calibri typography across
    the entire document, repeating header row across page breaks, non-splitting rows,
    and subtle zebra striping.
    """
    # Enforce uniform table font size across the entire document regardless of caller hint
    UNIFORM_TABLE_PT = 10.5
    center_cols = set(center_cols or [])
    highlight_rows = highlight_rows or {}

    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(4)
        cp.paragraph_format.keep_with_next = True
        rc = cp.add_run(caption)
        rc.bold = True
        rc.italic = True
        rc.font.name = "Calibri"
        rc.font.size = Pt(10.5)
        rc.font.color.rgb = RGB_SECONDARY

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Outer & inner borders (inserted before tblLayout/tblLook per strict OOXML CT_TblPr order)
    tblPr = tbl._tbl.tblPr
    borders_el = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="{header_hex}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{header_hex}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'</w:tblBorders>'
    )
    tbl_layout = tblPr.find(qn("w:tblLayout"))
    if tbl_layout is not None:
        tblPr.insert(list(tblPr).index(tbl_layout), borders_el)
    else:
        tblPr.append(borders_el)

    total_w = 6.55
    if col_widths is None:
        col_widths = [total_w / len(headers)] * len(headers)

    # Header row (strict CT_TcPr order: tcW -> shd -> tcMar -> vAlign)
    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(col_widths[j])
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{header_hex}"/>'))
        set_cell_margins(cell, top=70, bottom=70, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j in center_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.20
        r = p.add_run(str(htext))
        r.font.name = "Calibri"
        r.bold = True
        r.font.size = Pt(UNIFORM_TABLE_PT)
        r.font.color.rgb = RGB_WHITE

    # Body rows (strict CT_TcPr order: tcW -> shd -> tcMar -> vAlign)
    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        bg = highlight_rows.get(i, HEX_ZEBRA if i % 2 == 1 else "FFFFFF")
        is_total_row = isinstance(rdata[0], str) and (
            rdata[0].upper().startswith("TOTAL") or rdata[0].startswith("ALL") or rdata[0].startswith("**")
        )
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.width = Inches(col_widths[j])
            cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg}"/>'))
            set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j in center_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.20
            text_val = str(val).replace("**", "")
            r = p.add_run(text_val)
            r.font.name = "Calibri"
            r.font.size = Pt(UNIFORM_TABLE_PT)
            if is_total_row or (isinstance(val, str) and val.startswith("**")):
                r.bold = True
            r.font.color.rgb = RGB_BODY

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_plain_template_table(doc, headers, rows, col_widths, left_indent_in=0.55, row_height_in=0.34, hdr_height_in=0.45):
    """
    Matches the exact Page 2 Revision History / Distribution List aesthetic from the
    college template screenshot: light-grey (#D9D9D9) bold black header, crisp thin black
    borders, indented slightly from the left margin, generous writable row heights.
    """
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    # Strict CT_TblPr order: tblInd -> tblBorders
    tbl_ind = parse_xml(f'<w:tblInd {nsdecls("w")} w:w="{int(left_indent_in * 1440)}" w:type="dxa"/>')
    borders_el = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f'<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f'<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f'<w:insideV w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f'</w:tblBorders>'
    )
    tbl_layout = tblPr.find(qn("w:tblLayout"))
    if tbl_layout is not None:
        pos = list(tblPr).index(tbl_layout)
        tblPr.insert(pos, tbl_ind)
        tblPr.insert(pos + 1, borders_el)
    else:
        tblPr.append(tbl_ind)
        tblPr.append(borders_el)

    hdr_row = tbl.rows[0]
    hdr_row.height = Inches(hdr_height_in)
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(col_widths[j])
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="D9D9D9"/>'))
        set_cell_margins(cell, top=80, bottom=80, left=100, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(htext))
        r.font.name = "Calibri"
        r.bold = True
        r.font.size = Pt(10.5)
        r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        row.height = Inches(row_height_in)
        set_row_cant_split(row)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.width = Inches(col_widths[j])
            cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="FFFFFF"/>'))
            set_cell_margins(cell, top=60, bottom=60, left=100, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(10.5)
            r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    return tbl


def add_figure(doc, image_path, caption, width_inches=6.3):
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Figure image not found: {image_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(image_path, width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    rc = p_cap.add_run(caption)
    rc.font.name = "Calibri"
    rc.italic = True
    rc.bold = True
    rc.font.size = Pt(10.5)
    rc.font.color.rgb = RGB_SECONDARY
    return p_img

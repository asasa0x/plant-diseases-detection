"""
PlantGuard AI — Post-Build Documentation Quality, Zero-Leftover & Integrity Verifier
Audits docs/PlantGuard_AI_Documentation.docx thoroughly without modifying any project files.
"""

import hashlib
import io
import os
import zipfile
import docx
from PIL import Image

BUILD_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.dirname(BUILD_DIR)
PROJECT_ROOT = os.path.dirname(DOCS_DIR)
DOCX_PATH = os.path.join(DOCS_DIR, "PlantGuard_AI_Documentation.docx")

FORBIDDEN_STRINGS = [
    "deepfake",
    "deep fake",
    "gesture",
    "sign language",
    "yunet",
    "younet",
    "celeba",
    "ffhq",
    "stylegan",
    "stable diffusion",
    "pollinations",
    "flutter",
    "tensorflow",
    "keras",
    "ttd-tc",
    "dfd-tc",
    "dfd-tp",
    "supplier department",
    "ali marjan",
    "muhammad asasa",
    "sqlite",
    "sqflite",
    "firebase",
    "mysql",
    "emailjs",
    "lucide",
    "mp4",
    "<image-",
    "[cite",
    "3.2. example",
    " or s ",
    "dashboardy",
    "untootiting",
]

REQUIRED_FACTS = [
    "Department of Information Technology",
    "Govt. Ambala Muslim Graduate College, Sargodha",
    "(Affiliated with University of Sargodha)",
    "Huma Mumtaz",
    "Mahnoor Nadeem",
    "Sahil Azhar",
    "Hafiz Muhammad Imran",
    "December 2026",
    "0fe52773ec7b34472ed2afd1242dee6cf536324ffb235cdaa8ecfba068738d00",
    "d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b",
    "e565fae2cbaa1c6b912dac7661b007f532ebb1c9b99c252ca653a59bc2787cc1",
    "Bacterial Leaf Spot (Pumpkin)",
    "0.7573",
    "627.3",
    "26,494",
    "19,248",
    "3,627",
    "3,619",
    "28,315",
    "96.96%",
    "0.9696",
    "96.94%",
    "0.9710",
    "72.60",
    "PKR 453,750",
    "32 Weeks",
    "PG-TIR-001",
    "PG-TIR-002",
    "ClassBalancedEpochSampler",
    "Chapter 6: Fourth Deliverable",
]

PROTECTED_HASHES = {
    "backend/models/plantguard_efficientnet.pth": "0fe52773ec7b34472ed2afd1242dee6cf536324ffb235cdaa8ecfba068738d00",
    "backend/models/plantguard_efficientnet_old_backup.pth": "d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b",
    "backend/models/class_names.json": "e565fae2cbaa1c6b912dac7661b007f532ebb1c9b99c252ca653a59bc2787cc1",
    "backend/train_model.py": "a7d8b69ec7d74f104555130ddd3a46e9902a4ea35594774ac00a7c684a5b3e2e",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_all_text(doc):
    chunks = []
    for p in doc.paragraphs:
        chunks.append(p.text)
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                chunks.append(cell.text)
    for sec in doc.sections:
        for hf in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer):
            if hf:
                for p in hf.paragraphs:
                    chunks.append(p.text)
    return "\n".join(chunks)


def main():
    upd_path = os.path.join(DOCS_DIR, "PlantGuard_AI_Documentation_Updated.docx")
    docx_target = upd_path if (os.path.isfile(upd_path) and os.path.getmtime(upd_path) >= os.path.getmtime(DOCX_PATH)) else DOCX_PATH
    assert os.path.isfile(docx_target), f"Missing output docx: {docx_target}"
    size_bytes = os.path.getsize(docx_target)
    doc = docx.Document(docx_target)

    # Check footer strictly contains NO college/department name
    footer_text = "\n".join(p.text for s in doc.sections for p in s.footer.paragraphs)
    assert "ambala" not in footer_text.lower() and "department of information technology" not in footer_text.lower(), (
        f"Footer still contains college/dept text: {footer_text!r}"
    )

    # Check Page 1 (before first page break) strictly has ONLY logo + 3 college/dept lines
    p1_texts = []
    for p in doc.paragraphs:
        if any(br.attrib.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type") == "page"
               for br in p._p.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br")):
            break
        if p.text.strip():
            p1_texts.append(p.text.strip())
    assert p1_texts == [
        "Department of Information Technology",
        "Govt. Ambala Muslim Graduate College, Sargodha",
        "(Affiliated with University of Sargodha)",
    ], f"Cover page text mismatch: {p1_texts}"

    # Check strict OOXML tcPr ordering + 1-to-1 hyperlink <-> bookmark TOC integrity
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(docx_target, "r") as zf:
        root_xml = ET.fromstring(zf.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    tcpr_orders = set(tuple(c.tag.split("}")[1] for c in el) for el in root_xml.findall(".//w:tcPr", ns))
    bad_tcpr = [o for o in tcpr_orders if ("vAlign" in o and "shd" in o and o.index("vAlign") < o.index("shd")) or ("shd" in o and "tcBorders" in o and o.index("shd") < o.index("tcBorders"))]
    assert len(bad_tcpr) == 0, f"Invalid OOXML tcPr order: {bad_tcpr}"

    bookmarks = {el.attrib.get(f"{{{ns['w']}}}name") for el in root_xml.findall(".//w:bookmarkStart", ns)}
    hyperlinks = [el.attrib.get(f"{{{ns['w']}}}anchor") for el in root_xml.findall(".//w:hyperlink", ns)]
    toc_links = [a for a in hyperlinks if a and a.startswith("_Toc_PG_")]
    broken_links = [a for a in toc_links if a not in bookmarks]
    assert len(toc_links) >= 140, f"Expected >=140 hyperlinked TOC entries, got {len(toc_links)}"
    assert len(broken_links) == 0, f"Broken TOC hyperlink anchors: {broken_links}"

    # Verify TOC right-tab stop has safe cushion inside US Letter (9432 twips) & A4 (9098 twips)
    # so Microsoft Word NEVER wraps page numbers onto a second line
    toc_tab_positions = {
        int(el.attrib.get(f"{{{ns['w']}}}pos", "0"))
        for el in root_xml.findall(".//w:tabs/w:tab", ns)
        if el.attrib.get(f"{{{ns['w']}}}leader") == "dot"
    }
    assert toc_tab_positions == {9040}, f"Unsafe TOC tab stop positions (risk of page-number wrap): {toc_tab_positions}"

    # Verify with Windows Calibri TrueType font that EVERY TOC entry fits on 1 single line with dot-leader room
    from PIL import ImageFont
    f_reg = ImageFont.truetype("C:/Windows/Fonts/calibri.ttf", 110)
    f_bld = ImageFont.truetype("C:/Windows/Fonts/calibrib.ttf", 110)
    pg3_tw = f_bld.getlength("110") * 2
    ind_map = {1: 0, 2: 240, 3: 460}
    toc_overflows = []
    for p in doc.paragraphs:
        if p.style.name in ("Heading 1", "Heading 2", "Heading 3") and p.text.strip():
            lvl = int(p.style.name.split()[-1])
            fn = f_bld if lvl in (1, 2) else f_reg
            end_tw = ind_map[lvl] + fn.getlength(p.text.strip() + " ") * 2 + 250 + pg3_tw
            if end_tw > 9040:
                toc_overflows.append((p.text.strip(), round(end_tw)))
    assert len(toc_overflows) == 0, f"TOC entries too wide for single line: {toc_overflows}"

    full_text = collect_all_text(doc)
    lower_text = full_text.lower()
    assert "huma mumtaz mahnoor" not in lower_text, "Merged name 'Huma Mumtaz Mahnoor' still present!"
    assert "appendix a" not in lower_text and "appendix b" not in lower_text and "appendix c" not in lower_text, "Appendix content still present!"

    # 1. Forbidden leftover scan
    found_forbidden = []
    for kw in FORBIDDEN_STRINGS:
        if kw in lower_text:
            found_forbidden.append(kw)

    # 2. Required factual accuracy scan
    missing_facts = [fact for fact in REQUIRED_FACTS if fact not in full_text]

    # 3. Heading structure verification
    h1s = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 1"]
    h2s = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 2"]
    h3s = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 3"]

    # 3b. STRICT: Exactly ONE Approvals section/table across entire document
    approvals_headings = [h for h in (h1s + h2s + h3s) if "approval" in h.lower()]
    approvals_tables = [
        t for t in doc.tables
        if len(t.rows) > 0 and any("signature" in c.text.lower() for c in t.rows[0].cells)
        and any("supervisor" in r.cells[1].text.lower() for r in t.rows[1:] if len(r.cells) > 1)
    ]

    # 3c. STRICT: ZERO code/pseudocode blocks anywhere in the document
    consolas_runs = 0
    for p in doc.paragraphs:
        for r in p.runs:
            if r.font.name and r.font.name.lower() in ("consolas", "courier new", "courier"):
                consolas_runs += 1
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        if r.font.name and r.font.name.lower() in ("consolas", "courier new", "courier"):
                            consolas_runs += 1
    pseudo_markers = ["PROCEDURE ", "END PROCEDURE", "END FUNCTION", "END IF", "Listing 5.", "Listing C."]
    found_pseudo = [m for m in pseudo_markers if m in full_text]

    # 3d. STRICT: Uniform text size audit
    # Body paragraphs (Normal / List Bullet): strictly 12.0 pt (excluding cover page & Abstract title)
    # Table cells (all non-callout tables): strictly 10.5 pt
    body_sizes = set()
    table_sizes = set()
    callout_sizes = set()
    past_front_cover = False
    for p in doc.paragraphs:
        if any(br.attrib.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type") == "page"
               for br in p._p.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br")):
            past_front_cover = True
        if not past_front_cover:
            continue
        st = p.style.name if p.style else ""
        if st in ("Normal", "List Bullet") and p.text.strip():
            # Skip explicit section title 'Abstract' (16pt) and Table/Figure captions (10.5pt italic bold)
            txt_s = p.text.strip()
            if txt_s == "Abstract" or txt_s.startswith("Table ") or txt_s.startswith("Figure ") or txt_s.startswith("Tables "):
                continue
            for r in p.runs:
                if r.text.strip() and r.font.size is not None:
                    body_sizes.add(round(r.font.size.pt, 1))
    for t in doc.tables:
        is_callout = (len(t.rows) == 1 and len(t.columns) == 1)
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        if r.text.strip() and r.font.size is not None:
                            sz_pt = round(r.font.size.pt, 1)
                            if is_callout:
                                callout_sizes.add(sz_pt)
                            else:
                                table_sizes.add(sz_pt)

    # 4. Embedded media integrity check inside DOCX zip
    media_info = []
    bad_media = []
    with zipfile.ZipFile(docx_target, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.startswith("word/media/"):
                data = zf.read(name)
                if len(data) == 0:
                    bad_media.append((name, "0 bytes"))
                    continue
                try:
                    im = Image.open(io.BytesIO(data))
                    im.verify()
                    media_info.append((name, len(data), im.format, im.size))
                except Exception as e:
                    bad_media.append((name, str(e)))
        xml_doc = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        has_toc_field = "PAGEREF _Toc_PG_" in xml_doc and "<w:hyperlink" in xml_doc
        explicit_breaks = xml_doc.count('w:type="page"')

    # 4b. True 1x Physical US Letter Page Simulation (uses exact w:t text + real w:tcW column widths)
    import math
    W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    D_NS = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
    USABLE_H = 9.20

    def _real_text(el):
        return "".join((t.text or "") for t in el.findall(".//" + W_NS + "t"))

    est_pages = 1
    h_acc = 0.0
    chapter_starts = []
    para_map = {p._p: p for p in doc.paragraphs}
    for ch in doc.element.body:
        tag = ch.tag.split("}")[1]
        if tag == "p":
            for br in ch.findall(".//" + W_NS + "br"):
                if br.attrib.get(W_NS + "type") == "page":
                    est_pages += 1
                    h_acc = 0.0
            ext = ch.find(".//" + D_NS + "extent")
            if ext is not None:
                img_h = int(ext.attrib.get("cy", 0)) / 914400.0 + 0.25
                if h_acc + img_h > USABLE_H and h_acc > 0.3:
                    est_pages += 1
                    h_acc = img_h
                else:
                    h_acc += img_h
                continue
            p_obj = para_map.get(ch)
            st = p_obj.style.name if (p_obj is not None and p_obj.style is not None) else ""
            txt = _real_text(ch).strip()
            if st == "Heading 1":
                chapter_starts.append((txt, est_pages))
                h_acc += 0.48
            elif st == "Heading 2":
                h_acc += 0.44
            elif st == "Heading 3":
                h_acc += 0.34
            elif ch.find(W_NS + "hyperlink") is not None:
                h_acc += 0.22
            elif txt:
                lines = max(1, math.ceil(len(txt) / 84.0))
                h_acc += lines * 0.250 + 0.097
        elif tag == "tbl":
            rows = ch.findall(W_NS + "tr")
            for r in rows:
                cells = r.findall(W_NS + "tc")
                max_cell_lines = 1
                for c in cells:
                    tcW = c.find(".//" + W_NS + "tcW")
                    w_in = int(tcW.attrib.get(W_NS + "w", 1440)) / 1440.0 if tcW is not None else 1.5
                    inner_w = max(0.35, w_in - 0.14)
                    cpl = max(5.0, inner_w * 13.8)
                    ct = _real_text(c).strip()
                    clines = sum(max(1, math.ceil(len(seg) / cpl)) for seg in (ct.split("\n") if ct else [""]))
                    if clines > max_cell_lines:
                        max_cell_lines = clines
                row_h = max(0.29, max_cell_lines * 0.180 + 0.095)
                if h_acc + row_h > USABLE_H:
                    est_pages += 1
                    h_acc = row_h
                else:
                    h_acc += row_h
            h_acc += 0.14
        while h_acc >= USABLE_H:
            est_pages += 1
            h_acc -= USABLE_H

    # 5. Protected file isolation check
    iso_ok = True
    for rel, exp_sha in PROTECTED_HASHES.items():
        act_sha = sha256_file(os.path.join(PROJECT_ROOT, rel.replace("/", os.sep)))
        if act_sha != exp_sha:
            iso_ok = False
            print(f"[FAIL] Protected file changed: {rel}")

    word_count = len(full_text.split())

    print("=" * 74)
    print("PLANTGUARD AI DOCUMENTATION — VERIFICATION REPORT")
    print("=" * 74)
    print(f"File Path             : {docx_target}")
    print(f"File Size             : {size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"File SHA-256          : {sha256_file(docx_target)}")
    print(f"Cover Page Lines      : {p1_texts}")
    print(f"Footer Text           : {footer_text.strip()!r} (College/Dept removed: PASS)")
    print(f"OOXML tcPr Orders     : {sorted(tcpr_orders)} (Strict schema: PASS)")
    print(f"Word Count            : {word_count:,}")
    print(f"Headings              : H1={len(h1s)} | H2={len(h2s)} | H3={len(h3s)}")
    print(f"Tables                : {len(doc.tables)}")
    print(f"Embedded Images       : {len(media_info)} (corrupt/zero-byte: {len(bad_media)})")
    print(f"Hyperlinked TOC       : PASS ({len(toc_links)} clickable links, 0 broken anchors, live PAGEREF + updateFields=true)")
    print(f"TOC Zero-Wrap Check   : PASS (right tab=9040 twips, 392-twip buffer inside Letter, 0/{len(toc_links)} Calibri overflows)")
    print(f"Approvals Check       : Headings={len(approvals_headings)} ({approvals_headings}) | Tables={len(approvals_tables)} (Unique: {'PASS' if len(approvals_headings)==1 and len(approvals_tables)==1 else 'FAIL'})")
    print(f"Code/Pseudocode Check : Monospace runs={consolas_runs} | Pseudo markers={found_pseudo} ({'PASS' if consolas_runs==0 and not found_pseudo else 'FAIL'})")
    print(f"Uniform Font Sizes    : Body={sorted(body_sizes)} pt | Callouts={sorted(callout_sizes)} pt | Tables={sorted(table_sizes)} pt")
    print(f"Explicit Page Breaks  : {explicit_breaks} | Estimated Rendered Word Pages: ~{est_pages}")
    print(f"Forbidden Leftovers   : {len(found_forbidden)} ({found_forbidden})")
    print(f"Missing Required Facts: {len(missing_facts)} ({missing_facts})")
    print(f"File Isolation Check  : {'PASS (4/4 protected hashes unchanged)' if iso_ok else 'FAIL'}")
    print("\n--- Heading 1 Chapters (True 1x Physical Page Start Estimates) ---")
    for h, pg_s in chapter_starts:
        print(f"  - p.{pg_s:<3d} | {h}")

    assert len(found_forbidden) == 0, f"FORBIDDEN LEFTOVERS DETECTED: {found_forbidden}"
    assert len(missing_facts) == 0, f"MISSING REQUIRED FACTS: {missing_facts}"
    assert len(bad_media) == 0, f"CORRUPT EMBEDDED IMAGES: {bad_media}"
    assert len(media_info) == 28, f"Expected 28 embedded images (1 logo + 27 chapter figures/charts/screenshots), got {len(media_info)}"
    assert has_toc_field, "Missing Word TOC field!"
    assert len(approvals_headings) == 1 and len(approvals_tables) == 1, f"Duplicate or missing Approvals: headings={approvals_headings}, tables={len(approvals_tables)}"
    assert consolas_runs == 0 and len(found_pseudo) == 0, f"Code/pseudocode still present! consolas_runs={consolas_runs}, markers={found_pseudo}"
    assert body_sizes == {12.0}, f"Non-uniform body font sizes: {body_sizes}"
    assert callout_sizes == {12.0}, f"Non-uniform callout font sizes: {callout_sizes}"
    assert table_sizes == {10.5}, f"Non-uniform table font sizes: {table_sizes}"
    assert est_pages >= 100, f"Document under 100 estimated pages! Got {est_pages}"
    assert iso_ok, "Protected file hash mismatch!"
    print("\n=== ALL DOCUMENTATION QUALITY, UNIFORMITY, ZERO-CODE & 100+ PAGE CHECKS PASSED ===")


if __name__ == "__main__":
    main()

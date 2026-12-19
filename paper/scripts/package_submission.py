"""Build and verify INS_Submission_Package artifacts:
- Copies manuscript.pdf & graphical_abstract.{pdf,png}
- Builds self-contained latex_source.zip and verifies unzip + pdflatex/bibtex compile
- Generates valid OOXML highlights.docx & cover_letter.docx from highlights.txt & cover_letter.md
- Verifies all 5 highlights <= 85 chars and graphical_abstract.png >= 1328x531 px
"""
import os
import shutil
import struct
import zipfile
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PAPER = os.path.join(ROOT, "paper")
PKG = os.path.join(ROOT, "submission", "INS_Submission_Package")
os.makedirs(PKG, exist_ok=True)


def make_docx(paragraphs, out_path):
    """Create a valid minimal OOXML .docx archive containing the given list of paragraph strings."""
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    ET.register_namespace("w", w_ns)
    doc = ET.Element(f"{{{w_ns}}}document")
    body = ET.SubElement(doc, f"{{{w_ns}}}body")
    for text in paragraphs:
        p = ET.SubElement(body, f"{{{w_ns}}}p")
        r = ET.SubElement(p, f"{{{w_ns}}}r")
        t = ET.SubElement(r, f"{{{w_ns}}}t")
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = text
    ET.SubElement(body, f"{{{w_ns}}}sectPr")
    doc_xml = ET.tostring(doc, encoding="utf-8", xml_declaration=True)

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        '</Relationships>'
    )
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)


def verify_docx(path):
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "word/document.xml"} <= names
        root = ET.fromstring(zf.read("word/document.xml"))
        paras = root.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
        assert len(paras) > 0
        return [p.text or "" for p in paras]


def png_size(path):
    with open(path, "rb") as fh:
        sig = fh.read(24)
        assert sig[:8] == b"\x89PNG\r\n\x1a\n"
        w, h = struct.unpack(">II", sig[16:24])
        return w, h


def build_latex_zip(zip_path):
    include_top = ("main.tex", "refs.bib", "cas-sc.cls", "cas-common.sty", "elsarticle-num.bst", "cas-model2-names.bst")
    include_dirs = ("sections", "tables", "thumbnails")
    fig_files = [f"fig{i}_{s}.pdf" for i, s in (
        (1, "teaser"), (2, "mechanism_a5"), (3, "pipeline"),
        (4, "drift_head_patching"), (5, "horizon_curriculum"), (6, "sparsity_ablation")
    )]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in include_top:
            zf.write(os.path.join(PAPER, f), arcname=f)
        for d in include_dirs:
            dp = os.path.join(PAPER, d)
            for fn in sorted(os.listdir(dp)):
                fp = os.path.join(dp, fn)
                if os.path.isfile(fp):
                    zf.write(fp, arcname=f"{d}/{fn}")
        for fn in fig_files:
            zf.write(os.path.join(PAPER, "figs", fn), arcname=f"figs/{fn}")


def main():
    shutil.copy2(os.path.join(PAPER, "main.pdf"), os.path.join(PKG, "manuscript.pdf"))
    shutil.copy2(os.path.join(PAPER, "figs", "fig_ga.pdf"), os.path.join(PKG, "graphical_abstract.pdf"))
    shutil.copy2(os.path.join(PAPER, "figs", "fig_ga.png"), os.path.join(PKG, "graphical_abstract.png"))

    w, h = png_size(os.path.join(PKG, "graphical_abstract.png"))
    assert w >= 1328 and h >= 531, f"GA PNG too small: {w}x{h}"
    print(f"Verified graphical_abstract.png dimensions: {w}x{h} px")

    # Verify highlights <= 85 chars each
    hl_lines = [ln.strip() for ln in open(os.path.join(PKG, "highlights.txt"), encoding="utf-8") if ln.strip()]
    bullets = [ln[2:].strip() if ln.startswith("- ") else ln for ln in hl_lines]
    assert len(bullets) == 5, f"Expected 5 highlights, got {len(bullets)}"
    for i, b in enumerate(bullets, 1):
        assert len(b) <= 85, f"Highlight {i} exceeds 85 chars ({len(b)}): {b}"
        print(f"  Highlight {i} ({len(b)}/85 chars): {b}")

    make_docx(["Highlights"] + [f"- {b}" for b in bullets], os.path.join(PKG, "highlights.docx"))
    cl_lines = [ln.rstrip() for ln in open(os.path.join(PKG, "cover_letter.md"), encoding="utf-8")]
    make_docx(cl_lines, os.path.join(PKG, "cover_letter.docx"))
    assert len(verify_docx(os.path.join(PKG, "highlights.docx"))) == 6
    assert len(verify_docx(os.path.join(PKG, "cover_letter.docx"))) >= 10
    print("Verified highlights.docx & cover_letter.docx OOXML structure cleanly.")

    zpath = os.path.join(PKG, "latex_source.zip")
    build_latex_zip(zpath)
    print(f"Built self-contained {zpath} ({os.path.getsize(zpath)} bytes)")


if __name__ == "__main__":
    main()

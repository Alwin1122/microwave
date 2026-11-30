"""Apply the guide's remaining report edits without restyling the document."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(r"C:\Users\kriya\OneDrive\Desktop\recon\microwave\project")
DOC = ROOT / "results" / "BreaWave_Report-1st draft.docx"
BACKUP = ROOT / "results" / "BreaWave_Report-1st draft.before-guide-edits.docx"
FIGS = ROOT / "results" / "_reexport"
SLIDES = ROOT / "presentation" / "BreaWave Second Review 8.pptx"

MEDIA = {
    "word/media/image5.png": FIGS / "fig5_1.png",
    "word/media/image6.jpg": FIGS / "fig6_1.jpg",
    "word/media/image7.jpg": FIGS / "fig6_2.jpg",
    "word/media/image8.jpg": FIGS / "fig6_3a.jpg",
    "word/media/image9.jpg": FIGS / "fig6_3b.jpg",
}


def set_run_text(paragraph, text: str) -> None:
    if not paragraph.runs:
        paragraph.add_run(text)
        return
    paragraph.runs[0].text = text
    for run in paragraph.runs[1:]:
        run.text = ""


def replace_in_runs(paragraph, old: str, new: str) -> int:
    count = 0
    for run in paragraph.runs:
        if old in run.text:
            run.text = run.text.replace(old, new)
            count += 1
    return count


def find_paragraph(doc: Document, prefix: str) -> Paragraph:
    matches = [p for p in doc.paragraphs if p.text.startswith(prefix)]
    if len(matches) != 1:
        raise SystemExit(f"expected one paragraph starting {prefix!r}, found {len(matches)}")
    return matches[0]


def insert_paragraph_after(paragraph: Paragraph, text: str) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    new_para.style = paragraph.style
    if paragraph.runs:
        source = paragraph.runs[0]
        run = new_para.add_run(text)
        run.bold = source.bold
        run.italic = source.italic
        run.font.name = source.font.name
        run.font.size = source.font.size
    else:
        new_para.add_run(text)
    return new_para


def style_table_like_report(table: Table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.find(qn("w:tblPr"))
    if tbl_pr is None:
        tbl_pr = OxmlElement("w:tblPr")
        tbl.insert(0, tbl_pr)
    existing = tbl_pr.find(qn("w:tblStyle"))
    if existing is None:
        existing = OxmlElement("w:tblStyle")
        tbl_pr.append(existing)
    existing.set(qn("w:val"), "a1")


def fill(cell, text: str) -> None:
    cell.text = text


def main() -> None:
    if not BACKUP.exists():
        shutil.copy2(DOC, BACKUP)

    doc = Document(str(DOC))

    # Body edits that name both DMAS-R4 and the published DMAS-D4 are applied
    # after the global rename, so the published name is not rewritten.
    replacements = {
        "Breast cancer is one of the most frequently diagnosed cancers among women, and the outcome of treatment depends strongly on how early the disease is found.": (
            "Breast cancer is one of the most frequently diagnosed cancers among women, and the outcome of treatment depends strongly on how early the disease is found [8]."
        ),
        "and it is less dependable in dense breast tissue.": (
            "and it is less dependable in dense breast tissue [9]."
        ),
        "so its dielectric properties differ and it scatters microwaves differently [1].": (
            "so its dielectric properties differ and it scatters microwaves differently [10]."
        ),
        "Reviews of the field present it as a complement to the current clinical techniques, because the signals scattered back from the body change with the electrical properties of the tissue [1].": (
            "Reviews of the field present it as a complement to the current clinical techniques, because the signals scattered back from the body change with the electrical properties of the tissue [11], [1]."
        ),
        "Reviews of microwave imaging motivate it by the limitations of these techniques [1].": (
            "Reviews of microwave imaging motivate it by the limitations of these techniques [11], [1]."
        ),
        "false results [1] and a lower detection rate in dense breasts": (
            "false results [9] and a lower detection rate in dense breasts"
        ),
        "Microwave breast imaging falls into two broad families [1].": (
            "Microwave breast imaging falls into two broad families [11], [1]."
        ),
        "A coherence factor, which measures how well the antennas agree at a pixel, can weight the image to suppress clutter further, but a weight that is too strong suppresses the tumor signal and creates artifacts when the noise is high [4].": (
            "Hao et al. multiply that image by a coherence factor that has been turned down. They report that the factor at full strength dims the tumor echo and adds false bright spots when the noise is high [4]."
        ),
        "One recent study trains a graph attention network on simulated data to estimate the center and radius of a tumor directly from the backscattered signals of the antenna pairs, without forming an image [5].": (
            "Xie et al. do not form a focused image. On simulated echoes they build a graph of the antenna pairs, pass it through an attention network, and read out the tumor center and radius [5]."
        ),
        "Six positions are drawn, whereas a UM-BMID scan records 72.": (
            "Six positions are drawn, whereas a UM-BMID scan records 72. The diagram was drawn for this report."
        ),
        "Other models were also tried under the same fair test and recorded: a sinogram network reached an AUC of 0.50 and a PCA logistic model 0.45, both below the official single-scan result of 0.71.": (
            "Other models were also tried under the same test and recorded. A signal-only model reached an AUC of 0.69. Adding the scattering-feature formulas left the AUC at 0.68. A sinogram network reached an AUC of 0.50 and a PCA logistic model 0.45. All of these sit below the official single-scan result of 0.71."
        ),
        "the balanced-count rule of the fair test": (
            "the balanced-count rule of the same test"
        ),
        "Fig 6.1 shows the three reconstructions of one labeled scan, A2F1 of generation 1, which holds a 3 cm spherical tumor at (2.25, 2.25) cm. The scan was passed through Module 2 unchanged. Module 5 scored DAS highest (score 0.800, SNR 2.11, SCR 6.76, contrast 0.996), ahead of DMAS-D4 (0.259) and DMAS (0.229), so on quality alone DAS is selected. In this run DMAS was forced by the user for illustration, and the table under the images records this choice. The DMAS-D4 image is bright over most of the field of view because the fourth-root mapping compresses the dynamic range, which makes threshold-based region detection on it unreliable.": (
            "Fig 6.1 shows the three reconstructions of one labeled scan, phantom A2F1, which holds a 3 cm spherical tumor at (2.25, 2.25) cm. The scan is index 0 of the generation-3 S21 cube. It was passed through Module 2 unchanged, with the automatic quality score, an antenna offset of 0°, no axis flip, a 360° arc, phase-delay correction off, rotational-mean clutter removal, a wave speed of 2.1 × 10⁸ m/s and an 18 cm radius. That score selects DAS (score 0.758, SNR 1.46, SCR 5.97, contrast 0.997), ahead of DMAS-R4 (0.380) and DMAS (0.368). The green cross is the dataset label. The DMAS-R4 image is bright over most of the field of view because the fourth-root mapping compresses the dynamic range, which makes threshold-based region detection on it unreliable."
        ),
        "Fig 6.2 shows the blind DAS result for the same scan, obtained without using the label. The detected region lies at (2.0, 0.1) cm, about 2.2 cm from the labeled tumor. The region is in the neighborhood of the tumor but not on it, which is typical of the results over many scans given below.": (
            "Fig 6.2 shows the blind DAS result for the same scan, obtained without using the label. The best-scoring region lies at (0.95, −0.67) cm, 3.2 cm from the labeled tumor at (2.25, 2.25) cm. On this one scan the region is not on the tumor. The median over the generation-3 cohort is given below and is smaller than this example."
        ),
        "The A2F1 scan of Fig 6.2 is a generation 1 phantom and should not be read as typical of that generation.": (
            "The A2F1 scan of Fig 6.2 is one generation-3 phantom. Its 3.2 cm error on this scan is larger than the 1.96 cm median of Table 6.1, so the figure should not be read as a typical generation-3 result."
        ),
        "Module 6 keeps up to four candidate regions of the selected image, and Fig 6.3(a) shows them as numbered boxes on the DMAS image of scan A2F1. The best-scoring region, #1, lies next to the labeled tumor. Module 7 then rebuilds this region on a 96 × 96 grid directly from the measured signals, over a window of about 0.8 × 0.8 cm (Fig 6.3(b)). The refined image has a peak intensity of 3.88 and a mean intensity of 3.48 over the window, and its peak lies near (−1.7, −2.45) cm, so the outline and position of the region are measured on a grid about twenty-four times finer than the coarse image.": (
            "Module 6 keeps up to four candidate regions of the selected image, and Fig 6.3(a) shows them as numbered boxes on the DAS image of scan A2F1. The green cross is the dataset label at (2.25, 2.25) cm. The best-scoring region, #1, is at (0.95, −0.67) cm, 3.2 cm from that label. Module 7 then rebuilds this region on a 96 × 96 grid directly from the measured signals, over a window from 0.10 to 1.81 cm in x and from −1.43 to 0.10 cm in y (Fig 6.3(b)). The refined image has a peak intensity of 0.083 and a mean intensity of 0.057 over that window, so the outline and position of the region are measured on a grid about twenty-four times finer than the coarse image."
        ),
    }

    for old, new in replacements.items():
        hits = [p for p in doc.paragraphs if old in p.text]
        if len(hits) != 1:
            raise SystemExit(f"expected one hit for {old[:60]!r}, found {len(hits)}")
        paragraph = hits[0]
        if len(paragraph.runs) == 1 or old in paragraph.runs[0].text:
            # Prefer an in-run replacement so a bold lead-in stays put.
            if not replace_in_runs(paragraph, old, new):
                set_run_text(paragraph, paragraph.text.replace(old, new))
        else:
            count = replace_in_runs(paragraph, old, new)
            if count != 1:
                raise SystemExit(f"split run, could not replace {old[:60]!r}")

    renamed = 0
    for paragraph in doc.paragraphs:
        renamed += replace_in_runs(paragraph, "DMAS-D4", "DMAS-R4")
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    renamed += replace_in_runs(paragraph, "DMAS-D4", "DMAS-R4")
    print("renamed DMAS-D4 runs", renamed)

    equation = find_paragraph(doc, "DMAS-R4 in BreaWave is a contrast variant")
    set_run_text(
        equation,
        "DMAS-R4 in BreaWave is a contrast variant of DMAS: it applies a fourth-root mapping to the DMAS output to raise contrast (Equation (4.11)), and it does not form the fourth-order products of the published DMAS-D4 beamformer [7].",
    )
    caption = find_paragraph(doc, "(a) Candidate regions on the DMAS image")
    set_run_text(caption, "(a) Candidate regions on the DAS image")

    learning = find_paragraph(doc, "Learning-based methods have also appeared.")
    intro = insert_paragraph_after(
        learning,
        "Table 2.2 collects published detection and characterization figures that the project uses as context. Each number is the one stated by that paper. The measurement setup, the split and the task are not the same as in Chapter 6, so the table is not a ranking.",
    )
    table = doc.add_table(rows=6, cols=4)
    style_table_like_report(table)
    rows = [
        ["Study", "Task", "Reported result", "Restriction"],
        [
            "Reimer, Krenkevich and Pistorius, EuCAP 2020 [2]",
            "Detection",
            "Accuracy 85 ± 4% for logistic regression on the sinogram",
            "A subset. A later leave-one-shell-out test found that this model did not carry over.",
        ],
        [
            "Reimer and Pistorius, IEEE J-ERM 2022 [12]",
            "Detection",
            "ROC AUC 78 ± 3% for a sinogram network, leave-one-shell-out",
            "First visit only. No follow-up subtraction and no size task.",
        ],
        [
            "Reimer and Pistorius, Sensors 2023 [13]",
            "Image reading",
            "Sensitivity 63–100% in 11 studies; specificity 20–65% where it was reported",
            "Specificity is rarely reported.",
        ],
        [
            "Davis et al., IEEE TBME 2008 [14]",
            "Size and shape",
            "Size accuracy above 97%; shape accuracy above 70%",
            "Simulation with a known tumor response and added noise.",
        ],
        [
            "Conceição, O'Halloran, Jones and Glavin, PIER 2010 [15]",
            "Size, then shape",
            "Coarse size 93.05% and coarse shape 80.90%, both with LDA",
            "Simulation. Benign versus malignant is assigned from the surface of the sphere.",
        ],
    ]
    for row, values in zip(table.rows, rows):
        for cell, value in zip(row.cells, values):
            fill(cell, value)
    tbl = table._tbl
    tbl.getparent().remove(tbl)
    intro._p.addnext(tbl)

    list_anchor = find_paragraph(doc, "2.1\tComparison")
    insert_paragraph_after(
        list_anchor,
        "2.2\tPublished detection and characterization results\t6",
    )

    references = [
        '[7] S. A. Shah Karam, D. O\'Loughlin, and B. Mohammadzadeh Asl, “A Novel Sophisticated Form of DMAS Beamformer: Application to Breast Cancer Detection,” Biomedical Signal Processing and Control, vol. 74, art. no. 103516, 2022, doi: 10.1016/j.bspc.2022.103516.',
        '[8] H. Sung, J. Ferlay, R. L. Siegel, M. Laversanne, I. Soerjomataram, A. Jemal, and F. Bray, “Global Cancer Statistics 2020: GLOBOCAN Estimates of Incidence and Mortality Worldwide for 36 Cancers in 185 Countries,” CA: A Cancer Journal for Clinicians, vol. 71, no. 3, pp. 209–249, 2021, doi: 10.3322/caac.21660.',
        '[9] T. M. Kolb, J. Lichy, and J. H. Newhouse, “Comparison of the Performance of Screening Mammography, Physical Examination, and Breast US and Evaluation of Factors that Influence Them: An Analysis of 27,825 Patient Evaluations,” Radiology, vol. 225, no. 1, pp. 165–175, Oct. 2002, doi: 10.1148/radiol.2251011667.',
        '[10] M. Lazebnik et al., “A Large-Scale Study of the Ultrawideband Microwave Dielectric Properties of Normal, Benign and Malignant Breast Tissues Obtained from Cancer Surgeries,” Physics in Medicine and Biology, vol. 52, no. 20, pp. 6093–6115, 2007, doi: 10.1088/0031-9155/52/20/002.',
        '[11] N. K. Nikolova, “Microwave Imaging for Breast Cancer,” IEEE Microwave Magazine, vol. 12, no. 7, pp. 78–94, Dec. 2011, doi: 10.1109/MMM.2011.942702.',
        '[12] T. Reimer and S. Pistorius, “The Diagnostic Performance of Machine Learning in Breast Microwave Sensing on an Experimental Dataset,” IEEE Journal of Electromagnetics, RF and Microwaves in Medicine and Biology, vol. 6, no. 1, pp. 139–145, 2022, doi: 10.1109/JERM.2021.3076100.',
        '[13] T. Reimer and S. Pistorius, “Review and Analysis of Tumour Detection and Image Quality Analysis in Experimental Breast Microwave Sensing,” Sensors, vol. 23, no. 11, art. no. 5123, 2023, doi: 10.3390/s23115123.',
        '[14] S. K. Davis, B. D. Van Veen, S. C. Hagness, and F. Kelcz, “Breast Tumor Characterization Based on Ultrawideband Microwave Backscatter,” IEEE Transactions on Biomedical Engineering, vol. 55, no. 1, pp. 237–246, Jan. 2008, doi: 10.1109/TBME.2007.900564.',
        '[15] R. C. Conceição, M. O\'Halloran, E. Jones, and M. Glavin, “Investigation of Classifiers for Early-Stage Breast Cancer Based on Radar Target Signatures,” Progress In Electromagnetics Research, vol. 105, pp. 295–311, 2010, doi: 10.2528/PIER10051904.',
    ]
    anchor = find_paragraph(doc, "[6] ")
    for text in references:
        anchor = insert_paragraph_after(anchor, text)

    doc.save(str(DOC))
    print("saved text", DOC)

    # Replace figure bytes in place so the existing frames stay.
    tmp = DOC.with_suffix(".tmp.docx")
    with zipfile.ZipFile(DOC, "r") as src, zipfile.ZipFile(tmp, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename in MEDIA:
                data = MEDIA[item.filename].read_bytes()
            dst.writestr(item, data)
    tmp.replace(DOC)
    print("replaced figures")

    slide_count = 0
    slide_tmp = SLIDES.with_suffix(".tmp.pptx")
    with zipfile.ZipFile(SLIDES, "r") as src, zipfile.ZipFile(slide_tmp, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.startswith("ppt/slides/slide") and item.filename.endswith(".xml"):
                text = data.decode("utf-8")
                updated = text.replace("DMAS-D4", "DMAS-R4")
                if updated != text:
                    slide_count += updated.count("DMAS-R4") - text.count("DMAS-R4")
                    data = updated.encode("utf-8")
            dst.writestr(item, data)
    slide_tmp.replace(SLIDES)
    print("slide replacements", slide_count)


if __name__ == "__main__":
    main()

"""Briefing PDF: how the tumour call is made, in the order you would explain it.

Usage:
    python tools/write_model_brief.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT = Path(__file__).resolve().parent.parent
SLIDES = PROJECT / "results" / "slides"
CHARTS = PROJECT / "results" / "classification"
OUT = PROJECT / "results" / "reports" / "classification" / "how_to_explain_the_model.pdf"
NAVY = colors.HexColor("#1b365d")
RULE = colors.HexColor("#c5d0de")


def _styles():
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "b", parent=base["Normal"], fontName="Helvetica", fontSize=10.5, leading=14.6,
        alignment=TA_LEFT, spaceAfter=8,
    )
    return {
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=18, textColor=NAVY, spaceAfter=6, leading=22),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=13, textColor=NAVY, spaceBefore=10, spaceAfter=6, leading=16),
        "body": body,
        "lead": ParagraphStyle("lead", parent=body, fontSize=11, leading=15, textColor=colors.HexColor("#243044")),
        "note": ParagraphStyle("note", parent=body, fontSize=9, leading=12.2, textColor=colors.HexColor("#4a5568"), spaceAfter=8),
        "bullet": ParagraphStyle("bu", parent=body, fontSize=10.5, leading=14.2, leftIndent=4, spaceAfter=2),
        "formula": ParagraphStyle(
            "f", parent=body, fontName="Courier", fontSize=8.4, leading=11.4,
            backColor=colors.HexColor("#f4f7fb"), borderPadding=6, spaceAfter=8,
        ),
        "cell": ParagraphStyle("c", parent=body, fontSize=8.6, leading=11.2, spaceAfter=0),
        "head": ParagraphStyle("hd", parent=body, fontName="Helvetica-Bold", fontSize=8.6, leading=11.2, textColor=colors.white, spaceAfter=0),
        "caption": ParagraphStyle("cap", parent=body, fontSize=10, leading=13.4, spaceBefore=4, spaceAfter=8),
        "say": ParagraphStyle("say", parent=body, fontSize=10.5, leading=14.2, leftIndent=8, textColor=NAVY, spaceAfter=8),
    }


def _table(rows, widths, styles):
    cells = [
        [Paragraph(str(value), styles["head"] if row_i == 0 else styles["cell"]) for value in row]
        for row_i, row in enumerate(rows)
    ]
    table = Table(cells, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f7f9fc")),
        ("GRID", (0, 0), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def _figure(path: Path, width_cm: float, styles, caption: str):
    with PILImage.open(path) as pic:
        width_px, height_px = pic.size
    width = width_cm * cm
    height = width * height_px / width_px
    max_h = 16.5 * cm
    if height > max_h:
        height = max_h
        width = height * width_px / height_px
    return [Image(str(path), width=width, height=height), Paragraph(caption, styles["caption"])]


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#4a5568"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(1.7 * cm, 1.15 * cm, "Phantom research brief. Not a clinical diagnosis.")
    canvas.drawRightString(A4[0] - 1.7 * cm, 1.15 * cm, f"{doc.page}")
    canvas.restoreState()


def build() -> None:
    styles = _styles()
    story = []
    P = lambda text, key="body": Paragraph(text, styles[key])

    story.append(P("How the tumour call is made", "h1"))
    story.append(P(
        "A briefing on the University of Manitoba breast-phantom scans. "
        "The numbers below are research scores on phantoms. They are not a diagnosis, "
        "and they are not a benign-versus-malignant result.",
        "lead",
    ))

    story.append(P("1. What to say first", "h2"))
    story.append(P(
        "The study has two official results. On a first scan, with no earlier picture of that breast, "
        "a forest of 400 trees scores <b>71/100</b>. On a follow-up, after an earlier healthy scan of the same breast "
        "and the same sitting has been removed, a logistic model scores <b>97/100</b>. "
        "Both numbers are ranking scores on breasts the model had not trained on. A coin toss is 50. A perfect ranking is 100."
    ))
    story.append(P(
        "A third number, <b>50/100</b>, belongs to a hand-written checklist on the picture. "
        "That checklist is what draws the coloured boxes in the window. It said tumour on every tumour scan and on every healthy scan, "
        "so it scores the same as always answering tumour. It is a result we measured. It is not the result we report."
    ))
    story.append(P(
        "The answer key is the lab record in the file: a tumour was placed in that phantom, or the scan is healthy tissue. "
        "The BI-RADS field in these files is breast density. It is not used as a cancer label."
    ))

    story.append(P("2. What data we were given", "h2"))
    story.append(P(
        "The scans come from the UM-BMID phantom set. A phantom is a manufactured breast, not a patient. "
        "Each scan is the reflection measured at the same antenna that transmitted (S11), at 1,001 frequencies from 1 to 8 GHz, "
        "repeated around the breast. An empty-chamber measurement, taken with no breast present, is stored with the scan and is subtracted first. "
        "What remains is the breast, the skin, the antenna ring, and, on a tumour scan, the tumour."
    ))
    story.append(P(
        "The files are grouped into three generations. They were built at different times, with different materials and a different speed of the wave in the tank. "
        "The fair test keeps a scan only when that recording session contains both a tumour scan and a healthy scan, and it keeps the same number of each. "
        "That stops the day, or the hardware, from standing in for the label."
    ))
    story.append(_table([
        ["Generation", "What it is", "First-scan test", "Follow-up test", "Score inside the headline"],
        ["1", "Older phantoms. The wave speed used for pictures is higher, and the bright spot is a poor guide to the labelled tumour.", "66 scans", "46 scans", "First scan 67. Follow-up 86."],
        ["2", "Middle set. Tumour and healthy were not mixed inside a sitting in a way that hides the answer.", "2 scans", "Left out", "Too few to move the first-scan 71. Unsafe for a follow-up."],
        ["3", "Newest phantoms. Several healthy scans sit in the same session as the tumour scans. This is the generation the reconstruction window is set up for.", "200 scans", "200 scans", "First scan 72. Follow-up 99."],
    ], [2.2 * cm, 5.4 * cm, 2.6 * cm, 2.4 * cm, 4.6 * cm], styles))
    story.append(Spacer(1, 6))
    story.append(P(
        "The pictures later in this brief are generation 3, phantom A14F1, because that sitting has a labelled 3 cm tumour and a healthy scan of the same breast, "
        "and generation 3 is 200 of the 268 first-scan test scans. The headline 71 is not a generation-3-only number. "
        "It is the score on all 268 scans: 66 from generation 1, 2 from generation 2, and 200 from generation 3, from 27 phantoms, half tumour and half healthy. "
        "Generation 3 on its own is 72. The older phantoms are 67. Quoting only the newest set would hide that."
    ))
    story.append(P(
        "The follow-up test has 246 scans from 24 phantoms, again half and half: 46 from generation 1 and 200 from generation 3. "
        "Generation 2 is left out because the sitting itself separates tumour from healthy. A model could learn the sitting and look successful."
    ))

    story.append(P("3. Two calls, and they must stay separate", "h2"))
    story.append(P(
        "Every reconstruction does both of the following. Only the second one produced 71 and 97."
    ))
    story.append(_table([
        ["", "Picture checklist", "First scan", "Follow-up"],
        ["Learned from phantoms?", "No. The formula is fixed.", "Yes. A forest of 400 trees.", "Yes. Logistic regression."],
        ["What it reads", "Bright spots on one image.", "Summaries of the signal and of the image.", "Summaries of the signal after the shared ring is removed."],
        ["Yes if the score reaches", "0.45", "0.51 on the saved model. 0.50 is the untuned count.", "0.66"],
        ["Fair-test ranking", "50 / 100", "71 / 100", "97 / 100"],
        ["What the window shows", "The boxes and the YES line.", "The blue bar says 71. That is the study score, not this one picture.", "The blue bar says 97. Same warning."],
    ], [3.2 * cm, 4.4 * cm, 4.8 * cm, 4.8 * cm], styles))
    story.append(Spacer(1, 6))

    story.append(P("4. From a file to a picture", "h2"))
    story.append(P(
        "The picture exists so a person can see the scan, and so the checklist has something to mark. "
        "The trained first-scan model also reads a short list of numbers taken from that picture, together with numbers taken from the signal."
    ))
    story.append(P("The steps, in order:", "body"))
    for line in (
        "Subtract the empty-chamber measurement, so the cables and the empty tank are not the whole signal.",
        "Subtract the part that is the same at every antenna. Skin and the antenna ring look almost the same all the way around. A tumour does not.",
        "Keep the echoes that can come from inside the breast. In time, that window is about 0.71 to 5.71 nanoseconds.",
        "Add those echoes back up with delay-and-sum. Each point in a 12 cm by 12 cm map is bright where the antennas agree.",
        "The bright centre is tissue the antennas all see. It is shared by the tumour scan and the healthy scan of the same breast. Brightness alone is not the tumour.",
    ):
        story.append(P("&#8226;  " + line, "bullet"))
    story.append(Spacer(1, 4))
    story.append(P(
        "A follow-up adds one step before the model: subtract earlier healthy scans of that same phantom, taken in the same sitting. "
        "Tumour scans and healthy scans are given the same number of those references, at most three. "
        "The count of references cannot be the clue."
    ))

    story.append(P("5. The picture checklist, and why it scores 50", "h2"))
    story.append(P(
        "After the image is drawn, the program finds the brightest blobs. Each blob gets a confidence from a fixed mix of four things: "
        "it is brighter than the tissue around it, it is compact rather than a smear, it is not being ignored just because it sits near the centre, "
        "and it is brighter than the ring at the same distance from the centre. If that confidence reaches <b>0.45</b>, the blob is marked and the scan is called a tumour candidate."
    ))
    story.append(P(
        "YES when checklist confidence is at least 0.45.",
        "formula",
    ))
    story.append(P(
        "On the same 268 scans used for the 71, this checklist said YES on all 134 tumours and on all 134 healthy scans. "
        "It missed nothing, and it cleared nothing. A rule that always answers tumour has a ranking score of 50. "
        "On phantom A14F1 the tumour scan is marked YES at 0.83 and the healthy scan of the same breast is marked YES at 0.84. "
        "The cyan box is this checklist. The green cross is the lab position of the tumour. The checklist does not use that cross to decide where to draw the box, and on this example the box misses it."
    ))

    story.append(P("6. The first-scan model, the 71", "h2"))
    story.append(P(
        "The model that won the fair test most often is a <b>random forest</b> on the signal summaries and the image summaries together. "
        "A forest here is 400 separate decision trees. Each tree looks at the numbers and votes tumour or healthy. "
        "The score is the share of trees that vote tumour. A score of 0.51 means at least 204 of the 400 trees vote tumour. "
        "Each leaf of a tree must contain at least 3 scans, so one odd scan cannot become its own rule. "
        "Tumour and healthy are given equal weight while the trees are grown."
    ))
    story.append(P(
        "First-scan score = (trees voting tumour) / 400<br/>"
        "Call tumour when the score reaches 0.51.",
        "formula",
    ))
    story.append(P(
        "The numbers the forest reads are summaries, not the raw 1,001 frequencies. "
        "They describe how strong the echo is across frequency and across the breast time window, both before and after the shared antenna ring is removed, "
        "plus a short description of the reconstructed image: where the energy sits, how concentrated it is, and how confident the picture checklist was. "
        "The checklist confidence is one of those numbers. On its own it does not separate the classes, because it is high for healthy scans too. "
        "The forest's 71 comes from reading that number together with the signal."
    ))
    story.append(P(
        "Two cuts are easy to mix up. <b>0.50</b> is a round line used to count hits before any tuning. "
        "At that line the test, averaged over three different splits, caught about 99 tumours, missed about 35, raised about 58 false alarms, and correctly left about 76 healthy scans alone. "
        "That is about 74% of tumours found and 57% of healthy scans cleared. "
        "<b>0.51</b> is the cut stored with the saved forest. It was chosen on practice breasts only, at the line that catches the most tumours relative to false alarms. "
        "During the fair test those practice-breast cuts averaged about 0.52 and gave about 66% found and 65% cleared. "
        "The 71 is not either of those percentages. The 71 says that a tumour scan outranks a healthy scan about 71 times out of 100."
    ))
    story.append(P(
        "The 71 was measured while each test breast was hidden. After that measurement, one forest was saved for a new scan. "
        "That saved forest was fit on 1,457 scans, using the recipe the test had already chosen, and it carries the 0.51 cut. "
        "Scoring the saved forest on the scans it was fit on would not be the 71, and we do not report that."
    ))

    story.append(P("7. The follow-up model, the 97", "h2"))
    story.append(P(
        "A follow-up is a different problem. The same phantom has already been scanned healthy, in the same sitting. "
        "Those healthy scans are averaged and subtracted, the same number of them for a tumour scan and for a healthy scan, and never more than three. "
        "The model that won most often then reads only the signal summaries after the shared ring has also been removed. It does not need the picture. "
        "The model is <b>logistic regression</b>: each signal number gets a weight, the weights are learned on the practice breasts, "
        "the numbers are scaled on those same breasts, and the weighted sum is turned into a probability between 0 and 1. "
        "A penalty keeps the weights from becoming extreme. The two classes are given equal weight."
    ))
    story.append(P(
        "Follow-up score = probability from the weighted signal<br/>"
        "Call tumour when the probability reaches 0.66.",
        "formula",
    ))
    story.append(P(
        "At a round cut of 0.50 the follow-up caught about 110 of 123 tumours, missed about 13, raised about 10 false alarms, and cleared about 113 healthy scans. "
        "That is about 90% found and 92% cleared. The cut stored with the saved model is <b>0.66</b>. "
        "With the cuts chosen on practice breasts, the test finds about 88% of tumours and clears about 95% of healthy scans. "
        "The ranking score is 97, and it barely moves when the split changes. Generation 3 is about 99. Generation 1 is about 86. "
        "Tumours of 2 cm and under still rank at about 97, so the follow-up result is not only the large tumours."
    ))
    story.append(P(
        "The follow-up is higher because the healthy breast of that sitting has been taken out. What is left is the change. "
        "A first scan does not have that earlier scan, so it has to tell tumour from healthy tissue in one measurement. That is the harder problem, and it is the 71."
    ))

    story.append(P("8. How training and testing is done when there are few breasts", "h2"))
    story.append(P(
        "There are 27 phantoms in the first-scan test and 24 in the follow-up test. A random split of scans would put the same phantom on both sides, "
        "and the model would memorise that breast's skin and antenna pattern. The split is by phantom name. A phantom is never in both the practice set and the test set."
    ))
    story.append(P("The test is nested, so the hidden breasts do not help pick the winner:"))
    for line in (
        "The fair scans are divided into 5 groups of phantoms. One group is locked away.",
        "On the other phantoms, a smaller 4-group test tries the candidates: which summaries to use, forest or logistic, and whether training may also use scans that were not in the balanced fair set.",
        "The yes/no cut is chosen on those practice breasts only. The hidden breasts never vote on it.",
        "The winning recipe is then scored once on the locked group.",
        "The whole split is repeated 3 times. The reported score is the average. The first-scan 71 moves by about 2 points. The follow-up 97 moves by a fraction of a point.",
    ):
        story.append(P("&#8226;  " + line, "bullet"))
    story.append(Spacer(1, 4))
    story.append(P(
        "One more check trains a model on the recording setup alone: antenna radius, session number, and generation, with none of the microwave signal. "
        "That model scores about <b>47</b> on a first scan and about <b>49</b> on a follow-up. "
        "If it had scored well, the answer would have been the day or the hardware. It scores like a coin toss, which is what we want from that check."
    ))
    story.append(P(
        "During a test fold, the hidden phantoms are excluded from training. The forest may then use the fair scans of the remaining phantoms and, "
        "if that recipe won, the other scans of those same phantoms that were not part of the balanced test. "
        "That is the pool called fair-plus-other. It is why the saved first-scan forest lists 1,457 training scans. "
        "The follow-up recipe that won uses the fair scans only, 246 of them."
    ))

    story.append(P("9. The metrics, in the form you can write down", "h2"))
    story.append(P(
        "Ranking score, out of 100 = 100 times the chance that a random tumour scan scores higher than a random healthy scan.<br/>"
        "50 means the two groups overlap. 100 means every tumour scan scores above every healthy scan.<br/><br/>"
        "Found = tumours called tumour / all tumour scans.<br/>"
        "Cleared = healthy scans called healthy / all healthy scans.<br/>"
        "False alarms = healthy scans called tumour / all healthy scans.<br/><br/>"
        "Practice cut = the score line, fit on practice breasts only, that makes (found minus false alarms) as large as possible.<br/>"
        "That line is then frozen and applied to the hidden breasts.",
        "formula",
    ))
    story.append(_table([
        ["Result", "Ranking", "Found", "Cleared", "How to read the misses"],
        ["Picture checklist", "50", "100%", "0%", "Says tumour every time. 134 false alarms out of 134 healthy scans."],
        ["Setup only (day and hardware)", "47", "47%", "49%", "No signal was used. This is the leak check."],
        ["First scan, cut 0.50", "71", "74%", "57%", "About 99 caught, 35 missed, 58 false alarms, 76 cleared."],
        ["First scan, practice cut ~0.52", "71", "66%", "65%", "Same ranking. The cut trades some catches for fewer false alarms."],
        ["Follow-up, cut 0.50", "97", "90%", "92%", "About 110 caught, 13 missed, 10 false alarms, 113 cleared."],
        ["Follow-up, practice cut 0.66", "97", "88%", "95%", "Same ranking. Fewer false alarms, a few more misses."],
    ], [4.4 * cm, 2.2 * cm, 2.0 * cm, 2.2 * cm, 6.4 * cm], styles))
    story.append(Spacer(1, 6))
    story.append(P(
        "The ranking stays on one row when the cut changes. A cut only decides the yes/no line. It does not change which scans scored higher."
    ))
    story.append(P(
        "Size and position were measured with the same hidden-breast rule, and they are not the 71 or the 97. "
        "On a first scan the diameter is off by about 0.7 cm on average (about 0.6 cm on generation 3, about 1.1 cm on generation 1). "
        "On a follow-up the diameter error is about 0.4 cm (about 0.2 cm on generation 3, about 1.3 cm on generation 1). "
        "The coloured boxes are not this diameter estimate. They are the picture checklist."
    ))

    story.append(P("10. Numbers that look similar and mean something else", "h2"))
    story.append(P(
        "<b>80</b> is a generation-3 side check in which each scan is also compared with a scan of that phantom's fat shell alone. "
        "A patient does not come with a fat-only scan of the same breast, so 80 is not the number to quote as the result. "
        "It shows how much an ideal reference helps. The honest reference we can talk about for a return visit is the earlier healthy scan, which is the 97."
    ))
    story.append(P(
        "A small network that reads the signal as a picture of antennas versus frequency, and a logistic model on 20 compressed channels of that same picture, "
        "were trained and tested with the same hidden-breast rule. They scored <b>50</b> and <b>45</b>. "
        "They were not adopted. That 50 is a second, different 50 from the picture checklist. Neither one replaces the forest."
    ))
    story.append(P(
        "Published microwave papers on this dataset quote higher numbers under different splits and different metrics. "
        "The highest strict published ranking on these phantoms is about 78, on a leave-one-shell-out test, and about 90 only when the test breast's volume was already inside the training range and the tumour sat at antenna height. "
        "Those conditions are not this test. A method was kept here only when it raised the fair hidden-breast score. The network did not."
    ))

    story.append(PageBreak())
    story.append(P("11. The result pictures", "h2"))
    story.append(P(
        "Use the pictures in this order. Each one answers a question the previous one leaves open."
    ))

    story.append(P("Picture A. The three scores", "h2"))
    story.extend(_figure(
        SLIDES / "01_detection_scores.png", 16.2, styles,
        "<b>What it is.</b> The ranking scores on the fair phantom test. "
        "<b>What to say.</b> The left bar is the picture checklist, which was not trained and scores 50. "
        "The middle bar is the first-scan forest, 71. The right bar is the follow-up, 97. "
        "The dashed line is a coin toss. These are research scores, not a diagnosis, and 71 is not the accuracy of one picture.",
    ))

    story.append(P("Picture B. The extra checks on the same chart", "h2"))
    story.extend(_figure(
        CHARTS / "report_detection.png", 16.2, styles,
        "<b>What it is.</b> The same story with two more bars. "
        "<b>What to say.</b> Recording details alone score 47, so the model is not reading the session number. "
        "The single-scan bar is the 71. The earlier-healthy-scan bar is the 97. "
        "The last bar, 80, uses a fat-only scan of the same phantom. That scan would not exist for a patient, so 80 stays a side check.",
    ))

    story.append(PageBreak())
    story.append(P("Picture C. Why the checklist scores 50", "h2"))
    story.extend(_figure(
        SLIDES / "02_gen3_tumour_and_healthy.png", 16.4, styles,
        "<b>What it is.</b> Generation 3, phantom A14F1. Left: a scan with a labelled 3 cm tumour. Right: a healthy scan of that same phantom. "
        "Both images were built the same way: empty chamber removed, shared ring removed, then a 1 to 4 GHz image. "
        "<b>What to say.</b> The bright centre is on both. The cyan box is the picture checklist, and it says YES on both, at 0.83 and 0.84. "
        "The green cross is the labelled tumour. The white dot is simply the brightest point after a little smoothing. "
        "The box does not sit on the cross. This pair is why a bright spot is not a trained detection, and why the checklist scores 50.",
    ))

    story.append(PageBreak())
    story.append(P("Picture D. The reconstruction window, first scan", "h2"))
    story.extend(_figure(
        SLIDES / "gui_first_scan.png", 16.2, styles,
        "<b>What it is.</b> A screenshot of the real Reconstruction window after Run, on the generation-3 first scan of A14F1. "
        "The microwave data had the empty chamber removed, then the window subtracted the shared ring and drew the image. "
        "<b>What to say.</b> The blue bar is the study result: this picture is the first-scan case, whose fair-test score is 71, and the follow-up score of 97 is shown beside it. "
        "The green YES line under the bar is the picture checklist on this one image, confidence 1.00 against the 0.45 gate, spot size about 1.1 cm. "
        "That YES is not the 71. The coloured boxes are the same checklist. The green cross is the labelled tumour, and the boxes do not land on it. "
        "The bright centre is the shared tissue.",
    ))

    story.append(PageBreak())
    story.append(P("Picture E. The reconstruction window, follow-up", "h2"))
    story.extend(_figure(
        SLIDES / "gui_followup.png", 16.2, styles,
        "<b>What it is.</b> The same window, after the healthy scan from that sitting was subtracted from the tumour scan, then Run again. "
        "<b>What to say.</b> The blue bar now marks follow-up, 97, as the picture being shown. "
        "The image is dimmer and the bright centre has broken up, because the shared breast has been removed. "
        "The YES line is still the picture checklist, not the logistic model: confidence 1.00, overall 0.77, spot size about 2.3 cm. "
        "The boxes are still that checklist. The green cross is still the lab label. "
        "The 97 is the fair-test ranking of the logistic model across 24 held-out phantoms. It is not the confidence printed on this one screen.",
    ))

    story.append(P("12. A short close", "h2"))
    story.append(P(
        "If the room remembers three things, these are enough. "
        "The data are phantom scans with a lab label, and the score includes the older generations even though the pictures are generation 3. "
        "The boxes on the screen are a fixed checklist with a gate at 0.45, and that checklist scores 50 because it says tumour on healthy scans too. "
        "The trained results are a 400-tree forest at a cut of 0.51, scoring 71 on a first scan of a hidden breast, "
        "and a logistic model at a cut of 0.66, scoring 97 when an earlier healthy scan of that breast can be removed."
    ))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.7 * cm,
        title="How the tumour call is made",
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(OUT)


if __name__ == "__main__":
    build()

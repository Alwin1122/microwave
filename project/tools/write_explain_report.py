"""The tumour-detection report, in the order it should be explained.

Usage:
    python tools/write_explain_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from tools.write_model_brief import SLIDES, _figure, _footer, _styles, _table

OUT = PROJECT / "results" / "reports" / "classification" / "explaining_tumour_detection.pdf"


def build() -> None:
    styles = _styles()
    P = lambda text, key="body": Paragraph(text, styles[key])
    story = [
        P("How tumour detection works", "h1"),
        P(
            "A briefing for explaining the module. The numbers are research scores on University of Manitoba breast phantoms. "
            "They are not a diagnosis, and they are not a benign-versus-malignant result.",
            "lead",
        ),
        P("1. What this module decides", "h2"),
        P(
            "Tumour detection answers one question: does this scan contain a tumour, or is it healthy tissue? "
            "The model does not read the lab label to make that call. The label is used to teach it, and afterwards to check whether the call was right. "
            "The BI-RADS field in these files is breast density. It is not a cancer grade."
        ),
        P(
            "A first visit and a follow-up are different problems, so they use different models. "
            "A first visit has a single measurement. A follow-up can remove an earlier healthy scan of the same breast, taken in the same sitting. "
            "On a first scan a forest of 400 trees scores 71/100. On a follow-up, logistic regression scores 97/100. "
            "Both are ranking scores on breasts the model had not trained on. A coin toss is 50. A perfect ranking is 100."
        ),
        P("2. What data we were given", "h2"),
        P(
            "The scans come from the UM-BMID phantom set. A phantom is a manufactured breast, not a patient. "
            "Each scan is the reflection measured at the same antenna that transmitted, at 1,001 frequencies from 1 to 8 GHz, repeated around the breast. "
            "An empty-chamber measurement is stored with the scan and is subtracted first. What remains is the breast, the skin, the antenna ring, and, on a tumour scan, the tumour."
        ),
        P(
            "A scan is kept in the fair test only when that recording session contains both a tumour scan and a healthy scan, and the test keeps the same number of each. "
            "That stops the day, or the hardware, from standing in for the label."
        ),
    ]
    story.append(_table([
        ["Generation", "What it is", "First scan", "Follow-up", "Inside the score"],
        ["1", "Older phantoms. The bright spot is a poor guide to the labelled tumour.", "66 scans", "46 scans", "First scan 67. Follow-up 86."],
        ["2", "Tumour and healthy were not mixed inside one sitting.", "2 scans", "Left out", "Too few to move the 71. Unsafe for a follow-up."],
        ["3", "Newest phantoms. Healthy scans share the session with the tumour scans. This is the generation the pictures are taken from.", "200 scans", "200 scans", "First scan 72. Follow-up 99."],
    ], [1.6 * cm, 6.4 * cm, 2.2 * cm, 2.2 * cm, 5.2 * cm], styles))
    story.append(Spacer(1, 8))
    story.append(P(
        "The pictures at the end are generation 3, phantom A14F1, because that sitting has a labelled 3 cm tumour and a healthy scan of the same breast, "
        "and generation 3 is 200 of the 268 first-scan test scans. The headline 71 is not a generation-3-only number. "
        "It is the score on all 268 scans, from 27 phantoms, half tumour and half healthy: 66 from generation 1, 2 from generation 2, and 200 from generation 3. "
        "Quoting only the newest set would hide the older phantoms. Generation 3 on its own is 72. The older phantoms are 67."
    ))
    story.append(P(
        "The follow-up test has 246 scans from 24 phantoms, again half and half: 46 from generation 1 and 200 from generation 3. "
        "Generation 2 is left out because the sitting itself separates tumour from healthy. A model could learn the sitting and look successful."
    ))

    story.append(P("3. How a tumour shows in the signal", "h2"))
    story.append(P(
        "Skin and the antenna ring look almost the same from every antenna. A tumour is a compact inclusion, so it does not. "
        "The detector keeps that uneven part and throws the shared part away."
    ))
    story.append(P(
        "S_cal = S − S_empty<br/>"
        "S_rot = S_cal − mean over antennas<br/>"
        "S_follow = S_cal − mean of earlier healthy scans<br/>"
        "Keep echoes with 0.71 ns ≤ t ≤ 5.71 ns",
        "formula",
    ))
    story.append(P(
        "The empty chamber comes off first, so the cables and the empty tank are not the whole signal. "
        "Then the part that is the same at every antenna comes off. Echoes before 0.71 ns are the antenna. Echoes after 5.71 ns are past the breast. "
        "Those echoes are added back with delay-and-sum on a 12 cm by 12 cm map. A point is bright where the antennas agree. "
        "The bright centre is tissue every antenna sees. It is on the tumour scan and on the healthy scan of the same breast. Brightness alone is not the tumour."
    ))
    story.append(P(
        "A follow-up adds one step before the model. Earlier healthy scans of that same phantom, taken in the same sitting, are averaged and subtracted. "
        "Tumour scans and healthy scans are given the same number of those references, and never more than three. The count of references cannot be the clue."
    ))

    story.append(P("4. The models, the algorithms, and the thresholds", "h2"))
    story.append(P(
        "Every reconstruction makes two kinds of call. Only the learned calls produced 71 and 97. "
        "The checklist is what draws the coloured boxes. It is a result we measured. It is not the result we report."
    ))
    story.append(_table([
        ["Call", "Algorithm", "Threshold", "What the number means"],
        ["Picture checklist", "Fixed formula. Not trained.", "0.45", "YES on the picture. Ranking 50."],
        ["First scan", "Random forest: 400 decision trees.", "0.51 saved. 0.50 is the untuned count.", "Share of trees voting tumour. Ranking 71."],
        ["Follow-up", "Logistic regression.", "0.66 saved. 0.50 is the round count.", "Probability from the weighted signal. Ranking 97."],
    ], [3.2 * cm, 4.6 * cm, 4.6 * cm, 5.2 * cm], styles))
    story.append(Spacer(1, 8))
    story.append(P(
        "Forest score = (trees voting tumour) / 400<br/>"
        "Call tumour when that score reaches 0.51. That is at least 204 of the 400 trees.<br/>"
        "A leaf must hold at least 3 scans, so one odd scan cannot become its own rule. Tumour and healthy are given equal weight while the trees are grown.",
        "formula",
    ))
    story.append(P(
        "The forest reads summaries, not the raw 1,001 frequencies. The summaries describe how strong the echo is across frequency and across the breast time window, "
        "both before and after the shared ring is removed, plus a short description of the image: where the energy sits, how concentrated it is, and how confident the checklist was. "
        "The checklist confidence is one of those numbers. On its own it does not separate the classes, because it is high for healthy scans too. The 71 comes from reading it together with the signal."
    ))
    story.append(P(
        "Follow-up probability p = 1 / (1 + exp(−(b0 + sum bj zj)))<br/>"
        "zj = (xj − meanj) / stdj, from the practice breasts<br/>"
        "Call tumour when p reaches 0.66",
        "formula",
    ))
    story.append(P(
        "Each signal number gets a weight, learned on the practice breasts. The numbers are scaled on those same breasts. "
        "A penalty keeps the weights from becoming extreme, and the two classes are given equal weight. "
        "The follow-up model reads only the signal after the shared ring has been removed. It does not need the picture."
    ))
    story.append(P(
        "The checklist says YES when its confidence is at least 0.45. Each blob is scored on four fixed things: "
        "it is brighter than the tissue around it, it is compact rather than a smear, it is not ignored just because it sits near the centre, "
        "and it is brighter than the ring at the same distance from the centre. "
        "On the same 268 scans used for the 71, the checklist said YES on all 134 tumours and all 134 healthy scans. "
        "It missed nothing, and it cleared nothing. A rule that always answers tumour ranks at 50."
    ))

    story.append(P("5. How training and testing is done", "h2"))
    story.append(P(
        "There are 27 phantoms in the first-scan test and 24 in the follow-up test. "
        "A random split of scans would put the same phantom on both sides, and the model would memorise that breast’s skin and antenna pattern. "
        "The split is by phantom name. A phantom is never in both the practice set and the test set."
    ))
    story.append(P(
        "The test is nested, so the hidden breasts do not help pick the winner. "
        "The fair scans are divided into 5 groups of phantoms. One group is locked away. "
        "On the other phantoms, a smaller 4-group test chooses which summaries to use, forest or logistic, whether training may also use scans outside the balanced fair set, and the yes-or-no cut. "
        "The cut is chosen on the practice breasts only. The hidden breasts never vote on it. "
        "The winning recipe is scored once on the locked group. The whole split is repeated 3 times. "
        "The first-scan 71 moves by about 2 points. The follow-up 97 moves by a fraction of a point."
    ))
    story.append(P(
        "One more check trains a model on the recording setup alone: antenna radius, session number, and generation, with none of the microwave signal. "
        "It scores about 47 on a first scan and about 49 on a follow-up. If it had scored well, the answer would have been the day or the hardware. It scores like a coin toss, which is what that check is for."
    ))
    story.append(P(
        "After the hidden-breast measurement, one forest was saved for a new scan. It was fit on 1,457 scans, using the recipe the test had already chosen: "
        "the fair scans of the practice phantoms, plus their other scans. The follow-up recipe uses the fair scans only, 246 of them. "
        "Scoring the saved model on the scans it was fit on would not be the 71 or the 97, and that number is not reported."
    ))

    story.append(P("6. The metrics", "h2"))
    story.append(P(
        "Ranking, out of 100, is 100 times the chance that a random tumour scan scores higher than a random healthy scan. "
        "50 means the two groups overlap. 100 means every tumour scan scores above every healthy scan. "
        "Found is tumours called tumour, divided by all tumour scans. Cleared is healthy scans called healthy, divided by all healthy scans. "
        "The practice cut is the score line, fit on practice breasts only, that makes found minus false alarms as large as possible. That line is then frozen and applied to the hidden breasts. "
        "A cut only decides the yes-or-no line. It does not change which scans scored higher, so the ranking stays on one row when the cut changes."
    ))
    story.append(_table([
        ["Result", "Ranking", "Found", "Cleared", "How to read it"],
        ["Picture checklist, gate 0.45", "50", "100%", "0%", "Tumour every time. 134 false alarms of 134."],
        ["Setup only, no signal", "47", "47%", "49%", "Day and hardware. The leak check."],
        ["First scan, round cut 0.50", "71", "74%", "57%", "About 99 caught, 35 missed, 58 false alarms, 76 cleared."],
        ["First scan, practice cut about 0.52", "71", "66%", "65%", "Same ranking. The saved cut is 0.51."],
        ["Follow-up, round cut 0.50", "97", "90%", "92%", "About 110 caught, 13 missed, 10 false alarms, 113 cleared."],
        ["Follow-up, practice cut 0.66", "97", "88%", "95%", "Same ranking. Fewer false alarms."],
    ], [4.6 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 7.6 * cm], styles))
    story.append(Spacer(1, 8))
    story.append(P(
        "Generation 3 alone is 72 on a first scan and 99 on a follow-up. Generation 1 is 67 and 86. "
        "Tumours of 2 cm and under still rank at about 97 on a follow-up, so that result is not only the large tumours. "
        "The follow-up is higher because the healthy breast of that sitting has been taken out. A first scan does not have that earlier scan. That is the harder problem, and it is the 71."
    ))

    story.append(P("7. What to leave with", "h2"))
    story.append(P(
        "The data are phantom scans with a lab label. The pictures are generation 3, and the score still includes the older generations. "
        "The boxes on the screen are a fixed checklist with a gate at 0.45, and that checklist scores 50 because it says tumour on healthy scans too. "
        "The trained results are a 400-tree random forest at a cut of 0.51, scoring 71 on a first scan of a hidden breast, "
        "and logistic regression at a cut of 0.66, scoring 97 when an earlier healthy scan of that breast can be removed."
    ))

    story.append(PageBreak())
    story.append(P("8. The result pictures", "h2"))
    story.append(P("Each picture answers a question the previous one leaves open. Say what the picture is, then what it is not."))
    story.extend(_figure(
        SLIDES / "01_detection_scores.png", 16.2, styles,
        "The three scores. The left bar is the picture checklist, which was not trained and scores 50. "
        "The middle bar is the first-scan forest, 71. The right bar is the follow-up, 97. "
        "The dashed line is a coin toss. These are research rankings, not the accuracy of one picture, and not a diagnosis.",
    ))
    story.append(PageBreak())
    story.extend(_figure(
        SLIDES / "02_gen3_tumour_and_healthy.png", 16.4, styles,
        "Why the checklist scores 50. Generation 3, phantom A14F1. Left: a labelled 3 cm tumour. Right: a healthy scan of that breast. "
        "Both were built the same way: empty chamber removed, shared ring removed, then a 1 to 4 GHz image. "
        "The bright centre is on both. The cyan box says YES on both, at 0.83 and 0.84. "
        "The green cross is the labelled tumour. The white dot is the brightest point after a little smoothing. "
        "The box does not use the cross, and it does not sit on it.",
    ))
    story.append(PageBreak())
    story.extend(_figure(
        SLIDES / "gui_first_scan.png", 16.2, styles,
        "The reconstruction window, first scan of A14F1, after Run. The blue bar is the study score: this picture is the first-scan case, 71, with 97 beside it. "
        "The green YES line is the checklist on this one image: confidence 1.00 against the 0.45 gate, spot size about 1.1 cm. "
        "That YES is not the 71. The coloured boxes are the same checklist, and they do not land on the green cross. The bright centre is the shared tissue.",
    ))
    story.append(PageBreak())
    story.extend(_figure(
        SLIDES / "gui_followup.png", 16.2, styles,
        "The same window after the healthy scan from that sitting was subtracted, then Run again. The blue bar now marks follow-up, 97. "
        "The image is dimmer and the bright centre has broken up, because the shared breast has been removed. "
        "The YES line is still the checklist, not the logistic model: confidence 1.00, overall 0.77, spot size about 2.3 cm. "
        "The 97 is the ranking of that model across 24 held-out phantoms. It is not the confidence printed on this screen.",
    ))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.7 * cm,
        title="How tumour detection works",
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(OUT)


if __name__ == "__main__":
    build()

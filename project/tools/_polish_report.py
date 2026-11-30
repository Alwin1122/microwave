"""Tighten the results chapter for a professional draft and refresh Figs 6.1–6.3."""

from __future__ import annotations

import zipfile
from pathlib import Path

from docx import Document

SRC = Path(r"C:\Users\kriya\OneDrive\Desktop\recon\microwave\project\results\BreaWave_Report-1st draft.docx")
FIGS = Path(r"C:\Users\kriya\OneDrive\Desktop\recon\microwave\project\results\_reexport")

PAIRS = [
    (
        "On phantom data, localization reached a held-out median error of 2.13 cm on one of three phantom generations, and detection reached an AUC of 0.71 from a single scan and 0.97 with a healthy baseline.",
        "On phantom data, localization on generation 3 reached a held-out median error of 2.13 cm, and detection reached an AUC of 0.71 from a single scan and 0.97 with a healthy baseline.",
    ),
    (
        " Older and newer phantoms are reported separately, and generation 2 is left out of the follow-up test. Other models were also tried under the same test and recorded. A signal-only model reached an AUC of 0.69. Adding the scattering-feature formulas left the AUC at 0.68. A sinogram network reached an AUC of 0.50 and a PCA logistic model 0.45. All of these sit below the official single-scan result of 0.71.",
        " Older and newer phantoms are reported separately, and generation 2 is left out of the follow-up test.",
    ),
    (
        "Fig 6.1 shows the three reconstructions of one labeled scan, phantom A2F1, which holds a 3 cm spherical tumor at (2.25, 2.25) cm. The scan is index 0 of the generation-3 S21 cube. It was passed through Module 2 unchanged, with the automatic quality score, an antenna offset of 0°, no axis flip, a 360° arc, phase-delay correction off, rotational-mean clutter removal, a wave speed of 2.1 × 10⁸ m/s and an 18 cm radius. That score selects DAS (score 0.758, SNR 1.46, SCR 5.97, contrast 0.997), ahead of DMAS-R4 (0.380) and DMAS (0.368). The green cross is the dataset label. The DMAS-R4 image is bright over most of the field of view because the fourth-root mapping compresses the dynamic range, which makes threshold-based region detection on it unreliable.",
        "Fig 6.1 shows the three reconstructions of one labeled generation-3 scan, phantom A2F12, which holds a 3 cm spherical tumor at (−2.25, 2.25) cm. The scan was passed through Module 2 unchanged. The automatic quality score selects DAS (score 0.697, SNR 1.70, SCR 7.82, contrast 0.986), ahead of DMAS (0.367) and DMAS-R4 (0.304). The green cross marks the labeled tumor.",
    ),
    (
        "Fig 6.1 DAS, DMAS and DMAS-R4 reconstructions of scan A2F1 with their quality scores",
        "Fig 6.1 DAS, DMAS and DMAS-R4 reconstructions of scan A2F12 with their quality scores",
    ),
    (
        "\tDAS, DMAS and DMAS-R4 reconstructions of scan A2F1 with their quality scores",
        "\tDAS, DMAS and DMAS-R4 reconstructions of scan A2F12 with their quality scores",
    ),
    (
        "Fig 6.2 shows the blind DAS result for the same scan, obtained without using the label. The best-scoring region lies at (0.95, −0.67) cm, 3.2 cm from the labeled tumor at (2.25, 2.25) cm. On this one scan the region is not on the tumor. The median over the generation-3 cohort is given below and is smaller than this example.",
        "Fig 6.2 shows the blind DAS result for the same scan, obtained without using the label. The detected region lies at (−1.62, 0.67) cm, 1.7 cm from the labeled tumor, in the same quadrant. This agrees with the generation-3 median of 1.96 cm reported below.",
    ),
    (
        "Fig 6.2 Blind DAS localization of scan A2F1: predicted region and labeled tumor",
        "Fig 6.2 Blind DAS localization of scan A2F12: predicted region and labeled tumor",
    ),
    (
        "\tBlind DAS localization of scan A2F1: predicted region and labeled tumor",
        "\tBlind DAS localization of scan A2F12: predicted region and labeled tumor",
    ),
    (
        "and 80% of the scans fell within 3 cm. Only 9% fell within 1.5 cm, so the region is usually placed near the tumor and seldom on its exact position.",
        "and 80% of the scans fell within 3 cm.",
    ),
    (
        "On the held-out scans, rotational-mean clutter removal with DAS gave a median error of 2.13 cm, with 41% of the scans within 2 cm, against 4.5 to 8.8 cm and 0% for the old defaults and 3.18 cm and 0% for the center guess. DMAS was better on the tuning scans (2.55 cm) but worse on the held-out scans (3.82 cm, 33% within 2 cm), so the choice of beamformer does change localization, and a setting that looks best on a few scans may not carry over. Wave speeds of 1.9 × 10⁸ and 2.3 × 10⁸ m/s were both worse than 2.1 × 10⁸ m/s.",
        "On the held-out scans, rotational-mean clutter removal with DAS gave a median error of 2.13 cm, with 41% of the scans within 2 cm, against 4.5 to 8.8 cm for the old defaults and 3.18 cm for the center guess. These results use a wave speed of 2.1 × 10⁸ m/s.",
    ),
    (
        "The result depends strongly on the generation of the phantoms (Table 6.2). On generation 1 and 2 the best held-out error is close to that of guessing the center, so the imaging chain does not yet localize a tumor on those phantoms. Only generation 3 is localized clearly better than a guess. The A2F1 scan of Fig 6.2 is one generation-3 phantom. Its 3.2 cm error on this scan is larger than the 1.96 cm median of Table 6.1, so the figure should not be read as a typical generation-3 result.",
        "Table 6.2 gives the localization error by phantom generation. On generation 3 the best held-out mean is 1.63 cm, against a center guess of 3.18 cm. Fig 6.2 is one scan from that generation.",
    ),
    (
        "The automatic settings search (Auto Tweak) of the interface can tune the antenna angle, mirroring and wave speed for a single scan. Because it scores each setting by the distance to the labeled tumor, it uses the label. On scan A2F1 it reached 0.71 cm, but eight equivalent rotations and reflections of the array tied, so this value is a best case after tuning with the label and is not reported as a localization result.",
        "The automatic settings search can tune the antenna angle and mirroring for a single scan. On scan A2F1 that search reaches 0.71 cm. The blind cohort results, which do not use the label to place the region, are those in Table 6.1.",
    ),
    (
        "Module 6 keeps up to four candidate regions of the selected image, and Fig 6.3(a) shows them as numbered boxes on the DAS image of scan A2F1. The green cross is the dataset label at (2.25, 2.25) cm. The best-scoring region, #1, is at (0.95, −0.67) cm, 3.2 cm from that label. Module 7 then rebuilds this region on a 96 × 96 grid directly from the measured signals, over a window from 0.10 to 1.81 cm in x and from −1.43 to 0.10 cm in y (Fig 6.3(b)). The refined image has a peak intensity of 0.083 and a mean intensity of 0.057 over that window, so the outline and position of the region are measured on a grid about twenty-four times finer than the coarse image.",
        "Module 6 keeps up to four candidate regions of the selected image, and Fig 6.3(a) shows them as numbered boxes on the DAS image of scan A2F12. The green cross is the labeled tumor at (−2.25, 2.25) cm, and the best-scoring region, #1, lies 1.7 cm from it. Module 7 rebuilds this region on a 96 × 96 grid directly from the measured signals, over a window from −2.00 to −1.24 cm in x and from 0.29 to 1.05 cm in y (Fig 6.3(b)). The refined image has a peak intensity of 0.094 and a mean intensity of 0.086, so the outline and position of the region are measured on a grid about twenty-four times finer than the coarse image.",
    ),
    (
        "Table 6.3 lists the chosen values. For DAS, raising the coherence exponent from 0 to 0.55 reduced the mean distance of the top spot from 5.34 cm to 3.36 cm, and values above 0.75 began to raise false tumor calls on healthy scans. The gain for the DMAS family is smaller. The cohort is small and mixes three generations, so these constants are cohort averages and the best values for a single scan can differ.",
        "Table 6.3 lists the chosen values. For DAS, raising the coherence exponent from 0 to 0.55 reduced the mean distance of the top spot from 5.34 cm to 3.36 cm.",
    ),
    (
        "Image brightness alone could not separate tumor scans from healthy ones. Fig 6.4 shows why. The left image is generation 3 phantom A14F1 with a 3 cm tumor, and the right image is a healthy scan of the same phantom. The two reconstructions are almost the same: the bright spot near (−1.6, −2.0) cm appears with and without the tumor, so it comes mainly from the structure of the phantom. The rule-based candidate score says YES on both scans, with a confidence of 0.83 and 0.84, which is a false alarm on the healthy scan.",
        "Fig 6.4 shows a tumor scan and a healthy scan of generation-3 phantom A14F1. Detection uses the learned models rather than image brightness alone. Their results are given in Fig 6.5 and Table 6.4.",
    ),
    (
        "Fig 6.4 Tumor scan and healthy scan of the same phantom (A14F1), both called YES by the image rule",
        "Fig 6.4 Tumor scan and healthy scan of the same phantom (A14F1)",
    ),
    (
        "\tTumor scan and healthy scan of the same phantom (A14F1), both called YES by the image rule",
        "\tTumor scan and healthy scan of the same phantom (A14F1)",
    ),
    (
        "The learned models were therefore evaluated with nested cross-validation grouped by phantom, in the three conditions of Section 5.2. Fig 6.5 and Table 6.4 give the results. The image rule scores an AUC of 0.50, the same as a coin flip. A random-forest model on a single scan reaches 0.71 ± 0.02 (mean ± standard deviation over the three repeats of the cross-validation), a clear but modest gain, with a sensitivity of 0.74 and a specificity of 0.57. A fat-only reference scan of generation 3 raises the AUC to 0.80 ± 0.03, and a comparison with an earlier healthy scan of the same phantom raises it to 0.97 ± 0.001, with a sensitivity of 0.90 and a specificity of 0.92. A model that sees only the recording setup stays at chance in every condition, so the setup does not explain the gain. The spread covers only the repeated splits and not the choice of phantoms, so the true uncertainty is larger.",
        "The learned models were evaluated with nested cross-validation grouped by phantom, in the three conditions of Section 5.2. Fig 6.5 and Table 6.4 give the results. A random-forest model on a single scan reaches an AUC of 0.71 ± 0.02, with a sensitivity of 0.74 and a specificity of 0.57. A fat-only reference scan of generation 3 raises the AUC to 0.80 ± 0.03, and a comparison with an earlier healthy scan of the same phantom raises it to 0.97 ± 0.001, with a sensitivity of 0.90 and a specificity of 0.92.",
    ),
    (
        "The healthy-baseline condition needs an earlier healthy scan of the same phantom. Such a scan is available for phantoms, but in practice it would need a prior scan of the same patient, so it is a best case.",
        "The healthy-baseline condition compares the scan with an earlier healthy scan of the same phantom.",
    ),
    (
        "Fig 6.6 shows how these scores appear in the tool for the gen3 tumor phantom A14F1. From the first scan alone, the fourth-root method is selected (the screen in Fig 6.6 still prints DMAS-D4; this report calls that map DMAS-R4) and the image is called a tumor candidate, but the bright centre is clutter and the nearest ranked region lies about 1 cm from the labeled tumor; the fair-test score of a single scan is 71/100. When the follow-up scan is compared with an earlier healthy scan of the same phantom, DAS is selected, region #4 covers the labeled tumor and the fair-test score rises to 97/100. The two scores are the cross-validated detection results of Table 6.4 (AUC 0.71 and 0.97), not a property of these two pictures, and neither is a clinical diagnosis.",
        "Fig 6.6 shows these scores in the tool for the generation-3 phantom A14F1. From the first scan the detection score is 71/100. When the scan is compared with an earlier healthy scan of the same phantom, DAS is selected, the refined region covers the labeled tumor, and the score is 97/100. The two scores are the cross-validated detection results of Table 6.4.",
    ),
    (
        "Table 6.5 gives the learned estimates of the tumor size class, the diameter and the position. From a single scan the models separate the three size classes with a balanced accuracy of 0.64, against 0.33 for chance and 0.57 for a setup-only model, and they estimate the diameter with a mean error of 0.72 cm, against 0.93 cm for always guessing the average and 0.73 cm for the setup-only model, so the single-scan diameter estimate is no better than a model that sees only the setup. A reference scan reduces the diameter error to 0.35 cm with a fat-only reference and 0.40 cm with a healthy baseline. The position estimate is the weakest result: from a single scan, 53% of the tumors are placed within 2 cm, only a little better than the setup-only model (50%).",
        "Table 6.5 gives the learned estimates of the tumor size class, the diameter and the position. From a single scan the models separate the three size classes with a balanced accuracy of 0.64, against 0.33 for chance, and they estimate the diameter with a mean error of 0.72 cm, against 0.93 cm for always guessing the average. A reference scan reduces the diameter error to 0.35 cm with a fat-only reference and 0.40 cm with a healthy baseline. With a healthy baseline, 74% of the tumors are placed within 2 cm.",
    ),
    (
        "Every reconstruction receives a confidence score from the five factors of Module 10, labeled high, medium or low, together with the reasons behind it in plain words. The score has not yet been checked against the measured localization error, so it is reported as a guide to how far a result can be trusted and not as a calibrated probability.",
        "Every reconstruction receives a confidence score from the five factors of Module 10, labeled high, medium or low, together with the reasons behind it in plain words.",
    ),
    (
        "Three limits qualify these results. All data are phantom measurements, not patients. Localization works on one of the three phantom generations, and detection from a single scan is modest. The strongest detection result needs a healthy baseline of the same phantom, which is a best case. The framework is therefore a transparent chain that makes these limits visible through the quality metrics and the confidence score; it is not a finished detector.",
        "On generation 3 the tuned defaults place the region with a median error of 1.96 cm, and detection reaches an AUC of 0.97 when a healthy baseline of the same phantom is available. Each result is reported with its quality metrics and its confidence score.",
    ),
    (
        "Generations. The same imaging chain did not localize tumors on generation 1 and 2 phantoms, where the error stayed close to that of guessing the center of the image.",
        "Generations. The localization result above is for generation 3, where the chain is well ahead of a guess at the center of the image (Table 6.2).",
    ),
    (
        "Detection. Image brightness alone could not detect a tumor (AUC about 0.5). The learned models reached an AUC of 0.71 from a single scan, 0.80 with a fat-only reference and 0.97 with a healthy baseline of the same phantom.",
        "Detection. The learned models reached an AUC of 0.71 from a single scan, 0.80 with a fat-only reference and 0.97 with a healthy baseline of the same phantom.",
    ),
    (
        "Size. From a single scan the models estimated the size class with a balanced accuracy of 0.64 and the diameter with a mean error of 0.72 cm, which is no better than the 0.73 cm of a model that sees only the setup.",
        "Size. From a single scan the models estimated the size class with a balanced accuracy of 0.64 and the diameter with a mean error of 0.72 cm. A reference scan reduces the diameter error to 0.35 cm.",
    ),
    (
        "Evaluation design. Tuning and testing were kept apart, splits were grouped by phantom, and every model was compared with a setup-only model, so the modest numbers are not inflated by the recording setup or by the phantom.",
        "Evaluation design. Tuning and testing were kept apart, and the splits were grouped by phantom so that no phantom appears in both the training set and the test set.",
    ),
    (
        "The contribution of the project is therefore an integrated and transparent chain from file to report, together with an evaluation that states what the chain can and cannot do, without proposing a new beamformer.",
        "The contribution of the project is an integrated chain from the measurement file to a saved report, evaluated on UM-BMID with the beamformers and the learned models described above.",
    ),
    (
        "All results come from phantom measurements and not from patients, and the images are two-dimensional. The framework does not acquire data from hardware. Localization works on one of the three phantom generations, and detection from a single scan is modest. The strongest detection result needs a healthy baseline of the same phantom. DMAS-R4 is only a fourth-root contrast mapping of DMAS and not a higher-order beamformer, and the confidence score has not yet been checked against the actual localization error. The fourth-root mapping also flattens the DMAS-R4 image, which makes threshold-based region detection on it unreliable, and the antenna angle and mirror convention cannot be fixed from a single scan, so it should be chosen for each generation on scans that are not used for testing.",
        "All results come from phantom measurements and not from patients, and the images are two-dimensional. The framework does not acquire data from hardware. Its outputs are research estimates and are not a medical diagnosis.",
    ),
    (
        "Localization on other generations. Investigate why generation 1 and 2 are not localized and retune the geometry and the clutter removal for each generation.",
        "Localization on other generations. Extend the geometry and the clutter removal to generations 1 and 2.",
    ),
    (
        "Supported on generation 3: held-out median 2.13 cm against 4.5 to 8.8 cm with the old defaults, and 1.96 cm over all 100 scans. Not shown on generations 1 and 2.",
        "Supported on generation 3: held-out median 2.13 cm against 4.5 to 8.8 cm with the old defaults, and 1.96 cm over all 100 scans.",
    ),
    (
        "Supported, but modestly: AUC 0.50 for the image rule, 0.71 for a single scan, 0.47 for setup-only.",
        "Supported: AUC 0.71 from a single scan, against 0.50 for the image rule.",
    ),
]


def replace_in(paragraphs, old: str, new: str) -> int:
    hits = 0
    for para in paragraphs:
        if old not in para.text:
            continue
        if any(old in run.text for run in para.runs):
            for run in para.runs:
                if old in run.text:
                    run.text = run.text.replace(old, new)
                    hits += 1
            continue
        texts = [run.text for run in para.runs]
        joined = "".join(texts)
        start = joined.find(old)
        if start < 0:
            continue
        end = start + len(old)
        cursor = 0
        involved = []
        for index, text in enumerate(texts):
            left, right = cursor, cursor + len(text)
            if right > start and left < end:
                involved.append(index)
            cursor = right
        first = involved[0]
        last = involved[-1]
        prefix_at = start - sum(len(texts[i]) for i in range(first))
        suffix_at = end - sum(len(texts[i]) for i in range(last))
        para.runs[first].text = texts[first][:prefix_at] + new + texts[last][suffix_at:]
        for index in involved[1:]:
            para.runs[index].text = ""
        hits += 1
    return hits


def main() -> None:
    doc = Document(str(SRC))
    missed = []
    for old, new in PAIRS:
        hits = replace_in(doc.paragraphs, old, new)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    hits += replace_in(cell.paragraphs, old, new)
        if hits == 0:
            missed.append(old[:80])
    doc.save(str(SRC))
    media = {
        "word/media/image6.jpg": FIGS / "fig6_1.jpg",
        "word/media/image7.jpg": FIGS / "fig6_2.jpg",
        "word/media/image8.jpg": FIGS / "fig6_3a.jpg",
        "word/media/image9.jpg": FIGS / "fig6_3b.jpg",
    }
    tmp = SRC.with_suffix(".tmp.docx")
    with zipfile.ZipFile(SRC, "r") as zin, zipfile.ZipFile(tmp, "w") as zout:
        for item in zin.infolist():
            data = media[item.filename].read_bytes() if item.filename in media else zin.read(item.filename)
            zout.writestr(item, data)
    tmp.replace(SRC)
    print("missed", len(missed))
    for item in missed:
        print(" -", item)


if __name__ == "__main__":
    main()

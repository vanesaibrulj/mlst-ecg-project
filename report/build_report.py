"""Build the MLST report from the saved tables, source excerpts and record 200."""

from pathlib import Path
import os, csv, json, textwrap, statistics, re
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

R = Path(__file__).resolve().parents[1]
O = Path(os.environ.get("MLST_REPORT_DIR", R / "report"))
O.mkdir(parents=True, exist_ok=True)


def rows(path):
    return list(csv.DictReader(open(R / path)))


def nb(n, i):
    return "".join(
        json.load(open(next((R / "notebooks").glob(f"{n:02}*.ipynb"))))["cells"][i]["source"]
    )


def clip(src, a, b):
    if "/" in src and "\n" not in src:
        src = (R / src).read_text()
    ls = src.splitlines()
    i = next(i for i, s in enumerate(ls) if a in s)
    j = next(j for j, s in enumerate(ls) if j >= i and b in s)
    return textwrap.dedent("\n".join(ls[i : j + 1]))


for id, f in zip("ABGM", ["Arial", "Arial Bold", "Georgia Bold", "Courier New Bold"]):
    fm.registerFont(
        TTFont(
            id,
            str(
                Path(os.environ.get("MLST_FONT_DIR", "/System/Library/Fonts/Supplemental"))
                / (f + ".ttf")
            ),
        )
    )
fm.registerFontFamily("A", normal="A", bold="B", italic="A", boldItalic="B")
W, H = A4
L = 44
D = W - L * 2
c = canvas.Canvas(str(O / "MLST_ECG_Report.pdf"), pagesize=A4, pageCompression=1, invariant=1)
c.setTitle("ECG beat classification on unseen patients | MLST Project 16")
names = "Vanesa Ibrulj   /   Lamija Imširović   /   Tajra Halilović"
c.setAuthor(names)
ink = "#122056"
body = "#233257"
muted = "#526183"
indigo = "#424EB7"
berry = "#A02B55"
pale = "#EEEFFD"
fog = "#F5F6FC"
rule = "#D1D6ED"
white = "#FFFFFF"


def box(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def tx(x, y, t, z=11, f="A", col=ink, align="l", width=None):
    t = str(t)
    w = fm.stringWidth(t, f, z)
    if width and w > width + 0.2:
        raise ValueError(f"Page {p} text is too wide: {t} ({w:.1f} > {width:.1f})")
    if align == "r":
        x -= w
    if align == "c":
        x -= w / 2
    c.setFont(f, z)
    c.setFillColor(HexColor(col))
    c.drawString(x, H - y - z * 0.82, t)


def line(x, y, x1, y1, col=rule, size=0.6):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(size)
    c.line(x, H - y, x1, H - y1)


def para(t, sz=11.2, lead=15.7, color=body, after=11, dx=0, w=D, f="A"):
    global y
    if p in (3, 4, 9, 13, 14, 15, 17, 19):
        lead -= 1.1
        after -= 3
    a = Paragraph(
        t, ParagraphStyle("p", fontName=f, fontSize=sz, leading=lead, textColor=HexColor(color))
    )
    h = a.wrap(w, 800)[1]
    a.drawOn(c, L + dx, H - y - h)
    y += h + after


def sub(t):
    global y
    y += 6
    tx(L, y, t, 14, "B", indigo, width=D)
    y += 22


def note(t):
    para(t, 9.35, 12.8, muted, 12)


def panel(title, t):
    global y
    a = Paragraph(
        t, ParagraphStyle("p", fontName="A", fontSize=10.9, leading=15, textColor=HexColor(ink))
    )
    h = a.wrap(D - 31, 800)[1]
    box(L, y, D, h + 47, pale)
    box(L, y, 3, h + 47, indigo)
    tx(L + 15, y + 11, title, 11.5, "B", indigo)
    a.drawOn(c, L + 15, H - y - h - 31)
    y += h + 60


def table(header, bodyrows, weights, hi=(), z=10.3, rh=24, left=(0,)):
    global y
    for i, row in enumerate([header] + bodyrows):
        active = i - 1 in hi
        box(L, y, D, rh, ink if not i else pale if active else (fog if i % 2 else white))
        x = L
        for j, (val, weight) in enumerate(zip(row, weights)):
            w = D * weight / sum(weights)
            size = z if i else z - 0.45
            tx(
                x + 7 if j in left else x + w - 7,
                y + (rh - size) / 2,
                val,
                size,
                "B" if not i or active else "A",
                white if not i else indigo if active else body,
                "l" if j in left else "r",
                w - 13,
            )
            x += w
        y += rh
    line(L, y, L + D, y)
    y += 11


def code(label, text):
    global y
    ls = text.strip("\n").splitlines()
    size = min(9.3, (D - 24) / (max(map(len, ls)) * 0.601))
    h = 30 + (size + 3.1) * len(ls) + 8
    box(L, y, D, h, fog)
    tx(L + 11, y + 8, label, 9, "B", indigo, width=D - 20)
    y += 27
    for s in ls:
        tx(L + 11, y, s, size, "M", ink, width=D - 20)
        y += size + 3.1
    y += 22


def finish():
    print("page", p, "bottom", round(y))
    if y > 788:
        raise ValueError(f"Page {p} overflows at {y}")
    line(L, 792, W - L, 792)
    tx(L, 804, src, 8.25, "A", muted, width=D - 40)
    tx(W - L, 802, "%02d" % p, 10, "B", indigo, "r")
    c.showPage()


def page(label, title, source):
    global p, y, src
    finish()
    p += 1
    src = source
    c.bookmarkPage(str(p))
    c.addOutlineEntry(title, str(p))
    tx(
        L,
        31,
        "MLST     /     PROJECT 16                                      2026  /  2027",
        9,
        "B",
        muted,
    )
    tx(W - L, 31, label.upper(), 9, "B", indigo, "r")
    line(L, 52, W - L, 52)
    tx(L, 73, title, 24.5, "G", ink, width=D)
    y = 119


def graph(vals, x, top, w, h, dark=False):
    bg = ink if dark else fog
    fg = "#D5DEFF" if dark else indigo
    box(x, top, w, h, bg)
    for i in range(1, 20):
        line(x + i * w / 20, top, x + i * w / 20, top + h, "#283A74" if dark else "#dfe3f3", 0.4)
    for i in range(1, 5):
        line(x, top + i * h / 5, x + w, top + i * h / 5, "#283A74" if dark else "#dfe3f3", 0.4)
    path = c.beginPath()
    for i, v in enumerate(vals):
        a = x + w * i / (len(vals) - 1)
        b = H - top - h * 0.39 + v * h * 0.243
        (path.moveTo if i == 0 else path.lineTo)(a, b)
    c.setStrokeColor(HexColor(fg))
    c.setLineWidth(1.1)
    c.drawPath(path)


def url(x, yy, t, link):
    tx(x, yy, t, 9.6, "B", indigo, width=D)
    c.linkURL(
        link, (x, H - yy - 13, x + fm.stringWidth(t, "B", 9.6), H - yy + 1), relative=0, thickness=0
    )


def pct(v):
    return "%.1f%%" % (float(v) * 100)


def dec(v):
    return "%.3f" % float(v)


def num(v):
    return f"{int(v):,}"


# Recover each example from the original MLII samples and annotation index.
from collections import Counter
import sys

sys.path.insert(0, str(R / "demo"))
from build_viewer import load_signal
import pandas as pd
import wfdb

raw = R / "data/raw"
rows200 = pd.read_csv(R / "data/processed/beats.csv", dtype={"record": str})
rows200 = rows200.loc[rows200.record == "200"]
peaks = load_signal(raw, "200", rows200)["peaks"]
trace = wfdb.rdrecord(str(raw / "200"), channel_names=["MLII"]).p_signal[:, 0]
beats = []
for beat in [52, 295, 444]:
    sample = peaks[beat - 1]
    beats.append(dict(beat=beat, time_s=sample / 360, trace=trace[sample - 900 : sample + 900]))

# Fail on stale results, a different cohort or changed decisions in the worked examples.
pred = rows("s_preserving/beat_predictions.csv")
special = rows("s_specialist/predictions.csv")
spec = {r["model"]: r for r in rows("s_specialist/results.csv")}
assert len(pred) == len(special) == 47527
for a, b in zip(pred, special):
    assert all(a[k] == b[k] for k in ["record", "beat", "reference"])
assert [
    s["rf_specialist"]
    for s in special
    if s["record"] == "200" and s["beat"] in ("52", "295", "444")
] == ["V", "N", "N"]
ct = Counter((s["reference"], s["rf_specialist"]) for s in special)
counts = [[ct[a, b] for b in "NSVF"] for a in "NSVF"]
assert counts == [[40839, 1118, 174, 28], [54, 1701, 26, 0], [22, 48, 3120, 10], [213, 1, 75, 98]]
class_values = []
for i, row in enumerate(counts):
    hit = row[i]
    n = sum(row)
    calls = sum(r[i] for r in counts)
    class_values.append(
        (hit / calls, hit / n, 1 - (calls - hit) / (len(pred) - n), 2 * hit / (calls + n))
    )
assert (
    abs(statistics.mean(v[-1] for v in class_values) - float(spec["rf_specialist"]["macro_f1"]))
    < 1e-9
)
recordrows = []
for group in ["232", "200", "222", "Except 232", "All records"]:
    ix = [
        i
        for i, s in enumerate(special)
        if group == "All records"
        or group == s["record"]
        or (group == "Except 232" and s["record"] != "232")
    ]

    def scount(rs, key, positive):
        return sum(rs[i][key] == "S" and (rs[i]["reference"] == "S") == positive for i in ix)

    recordrows.append(
        [group, num(sum(special[i]["reference"] == "S" for i in ix))]
        + [
            num(scount(rs, key, pos))
            for pos in [True, False]
            for rs, key in [(pred, "rf_keep"), (special, "rf_specialist")]
        ]
    )
assert recordrows[-1][1:] == ["1,781", "1,216", "1,701", "2,328", "1,167"]

p = 1
src = "MLST   /   Machine Learning: Supervised Techniques                                  Academic year 2026/2027"
c.bookmarkPage("1")
c.addOutlineEntry("Project summary", "1")
box(0, 0, W, 362, ink)
tx(
    L,
    40,
    "MLST     /     PROJECT 16                                      RESEARCH REPORT     /     2026-27",
    10,
    "B",
    "#C5CFFF",
)
tx(L, 91, "ECG beat classification", 34, "G", white)
tx(L, 135, "on unseen patients", 34, "G", white)
tx(L, 198, "Early Detection of Cardiac Arrhythmias from ECG Signals", 13, "A", white)
graph(beats[0]["trace"], 0, 228, W, 130, True)
tx(L, 381, names, 12, "B", ink, width=D)
y = 419
sub("Why does the evaluation split matter?")
para(
    "We trained classifiers to label individual heartbeats in the MIT-BIH Arrhythmia Database. With the same Random Forest settings, randomly splitting beats gave a macro F1 of <b>0.903</b>. Holding out entire recordings reduced it to <b>0.484</b>. A third experiment removed shared signal windows while keeping the same patients. Its score of <b>0.842</b> suggests that shared samples explain only part of the gap."
)
sub("Can we reduce false alarms without losing S beats?")
para(
    "On 47,527 beats from 21 test patients, a binary classifier and a rhythm rule raised S precision from <b>34.3% to 59.3%</b> and recall from <b>68.3% to 95.5%</b> over the two-stage forest. Accuracy rose to <b>96.3%</b> and macro F1 to <b>0.758</b>. One recording drove the gain. Across the other 20, recall fell from 84.25% to 80.75%. Earlier test results informed this experiment, which needs independent confirmation."
)
panel(
    "Scope of the demonstration",
    "We classify beats offline using annotated locations and information from later samples. The project does not predict when an arrhythmia will begin. The trace above shows five seconds from record 200, lead MLII [1].",
)
note(
    "02-04   Research and data     /     05-08   Methods     /     09-12   Results     /     13-15   S specialist<br/>16-17   Viewer and themes     /     18   Conclusions     /     19-20   Reproduction and sources"
)
page(
    "Research question",
    "Why familiar beats are easier",
    "Research basis    /    Sources [1-8] are linked on page 20.",
)
para(
    "A long recording can contain thousands of similar beats. An educational viewer can help a student find unusual examples, compare their waveforms and see which labels the classifier confuses. Its usefulness on another person depends on whether the model learned patterns that transfer across recordings."
)
panel(
    "Hypothesis",
    "A random split puts the same patient’s rhythm and beat shapes on both sides of the split. If the model relies on that familiarity, removing overlap in time will reduce performance, and holding out patients entirely will reduce it further.",
)
sub("What earlier studies tell us")
para(
    "<b>Data and reproducibility.</b> Moody and Mark [3] describe how a common annotated database made arrhythmia detector comparisons possible. Goldberger and colleagues [4] describe the infrastructure for sharing physiological signals and software. We use the public release, retain record identifiers for auditing and recover each displayed beat from its original sample number."
)
para(
    "<b>Features.</b> De Chazal, O’Dwyer and Reilly [5] combine heartbeat intervals with ECG morphology and separate training and evaluation recordings. We follow this distinction between timing and shape. We also test their contributions separately by shuffling one group of inputs at a time."
)
para(
    "<b>Generalization.</b> Llamedo and Martínez [6] investigate feature selection for transfer across databases. Our recording-relative features address variation within MIT-BIH. The study also highlights a limit of our design, since testing on another hospital or device would be a stronger check."
)
para(
    "<b>Comparability.</b> Luz and colleagues [7] review how preprocessing, class definitions and evaluation protocols affect reported results. We hold the classifier fixed in the split comparison and use identical test rows for all final models."
)
para(
    "<b>Unit of prediction.</b> Hannun and colleagues [8] classify rhythms in single-lead ambulatory ECGs using a neural network. Their rhythm categories and recording-level task differ from our four beat groups. Comparing their headline score directly with ours would obscure those differences."
)
sub("Two questions guide the experiments")
para(
    "First, how much does performance change when an entire person is unseen? Second, can we use the rest of the recording to reduce errors while preserving the original supraventricular detections? Pages 5 and 9 compare the methods. Pages 13-15 examine the cost of revising S decisions."
)
page(
    "Dataset and labels",
    "From recordings to labelled beats",
    "Evidence    /    01_data_processing.ipynb   ·   report/methodology_partition_counts.csv   ·   MIT-BIH [1, 2]",
)
para(
    "MIT-BIH contains 48 half-hour, two-channel excerpts from 47 people, sampled at 360 Hz. Of these excerpts, 23 were sampled randomly and 25 were selected to include less common rhythms [1]. We use the modified lead II channel (MLII), selected by name. We exclude paced records 102, 104, 107 and 217."
)
sub("One target for each annotated beat")
table(
    ["Group", "MIT-BIH symbols", "Meaning in this project"],
    [
        ["N", "N, L, R, e, j", "Normal and related beats, including bundle branch blocks"],
        ["S", "A, a, J, S", "Supraventricular ectopic beats"],
        ["V", "V, E", "Ventricular ectopic beats"],
        ["F", "F", "Fusion of a ventricular and a normal beat"],
        ["Q", "/, f, Q", "Paced, fusion with paced, or unclassifiable. Excluded."],
    ],
    [56, 113, 338],
    left=(0, 1, 2),
    z=10,
    rh=21,
)
para(
    "This grouping follows the AAMI-style categories used in heartbeat studies [5]. N includes several distinct beat types. At least two cardiologists annotated the source recordings and resolved disagreements [1]. These labels offer a consistent reference, although borderline morphology and grouping choices can still affect errors."
)
sub("How the cohort changes")
table(
    ["Partition", "Records", "Beats", "N", "S", "V", "F"],
    [
        [a] + [num(r[k]) for k in ["records", "beats", "N", "S", "V", "F"]]
        for a, r in zip(
            ["DS1 training", "DS2 published", "DS2 without 202"],
            rows("report/methodology_partition_counts.csv"),
        )
    ],
    [122, 64, 77, 72, 60, 60, 49],
    hi=(2,),
)
note(
    "The last row is a subset of DS2. The first two rows contain 100,630 retained beats. We remove 15 Q beats after creating the 100,645 complete windows so they can still supply neighbouring beat times."
)
sub("Why we removed a recording")
para(
    "The published split places record 201 in DS1 and record 202 in DS2. They belong to the same person [2]. Removing all 2,134 beats from 202 leaves 21 distinct test patients. The model sees no recordings from these patients during fitting."
)
panel(
    "A large dataset with few independent examples",
    "N makes up 88.7% of the final test beats. S rises from 1.85% in training to 3.75% in testing. One recording supplies 372 of the 414 training F beats. Thousands of observations from one person provide limited evidence about other people.",
)
page(
    "Signal processing",
    "What the model sees",
    "Source    /    notebooks/01_data_processing.ipynb   ·   notebooks/random_forest_features.py",
)
para(
    "For each annotation at sample p, we take 90 samples before p and 144 starting at p. This gives 234 values over 0.65 seconds. We skip both end beats and any incomplete window. The two RR intervals measure the time from the previous beat and to the next beat in seconds."
)
code(
    "01    /    Window extraction     ·     01_data_processing.ipynb",
    clip(nb(1, 10), "for i in range(1, len(peaks)", "beat = sig["),
)
sub("Feature sets for the initial models")
para(
    "<b>Logistic regression, 236 inputs.</b> We concatenate the two intervals and 234 raw MLII samples. The pipeline standardizes each column using training statistics. This creates a linear reference without imposing a waveform template."
)
para(
    "<b>Original classifiers, 43 inputs.</b> We divide each interval by the mean of up to 20 preceding RR intervals within the same recording. We keep both raw and relative intervals. We subtract each beat’s mean voltage and average groups of six samples. This retains 39 shape measurements and reduces sensitivity to a constant voltage offset."
)
code(
    "02    /    Timing and morphology     ·     random_forest_features.py",
    clip("notebooks/random_forest_features.py", "earlier_rr =", "blocks = centered"),
)
para(
    "<b>Context classifiers, 46 inputs.</b> We derive 14 timing, five shape, 14 rhythm and 13 template features independently for each recording. A centred 21-interval median describes local rhythm. Template differences compare a beat with typical shapes in that recording. No labels enter these calculations."
)
note(
    "Both the following interval and the centred reference use future information. The recording has to be available before this analysis can run as evaluated."
)

page(
    "Experimental design",
    "Separating overlap from familiarity",
    "Evidence    /    04_split_comparison.ipynb   ·   08_methodology_audit.ipynb   ·   methodology_split_control.csv",
)
para(
    "We fixed a 40-tree Random Forest at depth 12 and changed only how DS1 was divided into four folds. Every beat was predicted once while held out. The bars show macro F1 calculated after pooling those predictions. This experiment isolates the split choice from hyperparameter tuning."
)
for i, (t, v) in enumerate(
    [("Random beats", 0.90255), ("Time blocks with purge", 0.84193), ("Whole records", 0.48387)]
):
    tx(L, y + 5, t, 10.4, "B")
    box(L + 133, y, 310, 20, fog)
    box(L + 133, y, 310 * v, 20, [muted, muted, indigo][i])
    tx(W - L, y + 4, dec(v), 11, "B", ink, "r")
    y += 29
y += 4
note(
    "Figure 1. The scale runs from zero to one. Grouping entire records reduces macro F1 by 0.419 compared with random beats."
)
table(
    ["Held out", "Wave overlap", "Context overlap", "S recall", "V recall", "F recall"],
    [
        [a, b, d] + [pct(r[k + "_sensitivity"]) for k in "svf"]
        for a, b, d, r in zip(
            ["Random beats", "Purged blocks", "Whole records"],
            ["27.6%", "0%", "0%"],
            ["100%", "0%", "0%"],
            rows("report/methodology_split_control.csv"),
        )
    ],
    [110, 90, 101, 70, 70, 66],
    hi=(2,),
)
para(
    "<b>Random beats.</b> Stratification distributes labels across folds, but 14,056 validation windows share raw samples with training windows. Every validation beat shares some timing or signal context, including the history of up to 20 prior intervals."
)
para(
    "<b>Purged blocks.</b> We divide each record into four consecutive blocks. For each held-out block, we discard training rows whose signal or timing spans intersect the validation spans. The same people still appear on both sides."
)
code(
    "03    /    Remove intersecting training rows     ·     08_methodology_audit.ipynb",
    clip(nb(8, 12), "val_idx = np.flatnonzero", "assert not overlaps_reference"),
)
para(
    "<b>Whole records.</b> GroupKFold keeps every DS1 record in one fold. No waveform or timing data cross folds. Rare patterns can now disappear from training. Record 208 alone supplied 327 of 331 correctly classified F beats under random splitting. Grouped validation detected none."
)
note(
    "Blocking also changes training size, time distribution and class coverage. The differences support a role for patient familiarity, but they cannot measure a pure causal effect of overlap."
)
page(
    "Model development",
    "How we trained the classifiers",
    "Evidence    /    Notebooks 02, 03, 06 and 07   ·   report/results_*_cv.csv",
)
para(
    "DS1 supplied every fitted parameter. For model selection we held out whole recordings in four folds and averaged the four macro F1 scores. We then refitted the chosen settings on DS1. The baseline settings were fixed in advance."
)
sub("Simple baselines")
para(
    "<b>Majority class.</b> Predict N for every beat. <b>Multinomial logistic regression.</b> A linear score for each class becomes a probability through softmax, exp(score) divided by the sum of all four exponentials. We allow 2,000 iterations and compare plain and class-balanced loss."
)
sub("Three nonlinear alternatives")
para(
    "<b>Random Forest (RF).</b> Each tree splits a bootstrap sample to reduce class impurity. We average tree probabilities. We use 40 trees, 65% sampling, square-root feature sampling, at least four rows per leaf and class balancing in each bootstrap. Depth 8 scored higher than depth 16."
)
para(
    "<b>Support vector machine (SVM).</b> The penalty C sets the cost of margin violations. The radial basis kernel gives more influence to nearby beats, with similarity exp(-gamma × squared distance). We tested a balanced linear model and three radial settings. Scaling is fitted inside each training fold."
)
code(
    "04    /    SVM and scaling pipeline     ·     06_svm.ipynb",
    clip(nb(6, 6), "def make_svm", "return Pipeline"),
)
para(
    "<b>XGBoost.</b> Each new tree corrects errors in the current multiclass log-loss objective. We tried depth 3 with 150 trees and depth 5 with 250 trees. For each we used class weight exponents 0, 0.5 and 1. We normalized weights proportional to (n / (4 × class count)) raised to that exponent. The learning rate was 0.05."
)
table(
    ["Selected original model", "Winning setting", "Mean F1", "Fold SD"],
    [
        ["Random Forest", "Depth 8, 40 trees", "0.499", "0.105"],
        ["SVM", "RBF, C = 10, balanced, gamma = scale", "0.430", "0.091"],
        ["XGBoost", "Depth 3, 150 trees, exponent 1", "0.497", "0.121"],
    ],
    [140, 225, 75, 67],
    z=10,
    left=(0, 1),
)
note(
    "These fold means describe model selection. The split experiment on page 5 pools predictions and uses a different fixed depth. Large fold standard deviations reflect variation across the held-out recordings."
)
page(
    "Model refinement",
    "Keeping the original S decisions",
    "Source    /    notebooks/train_context.py   ·   s_preserving/train_preserving.py   ·   s_preserving/README.md",
)
para(
    "Our first update let the forest and XGBoost compare each beat with the rest of its recording. Grouped validation improved. On DS2, however, both updated models lost many true S detections. We then tested whether a second stage could improve the other three labels while holding every original S decision fixed."
)
sub("How the two stages work")
para(
    "<b>Stage 1.</b> Run the original four-class model. Keep a prediction of S immediately. All remaining beats must be assigned N, V or F. A missed S cannot be recovered and a false S cannot be removed by the second stage."
)
para(
    "<b>Stage 2.</b> For RF and XGBoost, choose the highest context score among N, V and F. For SVM, train a separate classifier on 50,026 non-S training beats. We tried C values of 1 and 10 with weight exponents 0.5 or 1. The second SVM uses C = 10 and exponent 0.5."
)
code(
    "05    /    Combine the predictions     ·     s_preserving/train_preserving.py",
    clip("s_preserving/train_preserving.py", "def preserve(", "return np.where"),
)
sub("What grouped development scores suggest")
table(
    ["Model", "Original", "Context alone", "Two-stage"],
    [
        ["Random Forest", "0.499", "0.611", "0.552"],
        ["SVM", "0.430", "No four-class fit", "0.532"],
        ["XGBoost", "0.497", "0.615", "0.547"],
    ],
    [158, 96, 148, 105],
)
para(
    "For each tree family we tested six context settings. Among settings within 0.005 of the best mean fold macro F1, we chose the highest pooled macro F1. RF used depth 9 and 72 trees. XGBoost used depth 4 and 160 trees. Both used weight exponent 1."
)
panel(
    "Development and test results tell different stories",
    "Both context models scored higher than their two-stage versions on DS1. The ordering reversed on the filtered DS2 set. The DS2 errors motivated the second experiment. Its apparent advantage needs independent replication.",
)
page(
    "Evaluation protocol",
    "What counts as success?",
    "Source    /    notebooks/context_evaluation.py   ·   report/results_context_per_class.csv",
)
para(
    "We evaluate all methods on the same ordered rows, with labels N, S, V and F. The code checks the training and test record lists and the expected number of beats before any direct comparison. The original baseline notebook used the published DS2, so we reran its baselines on this common subset."
)
code(
    "06    /    Guard the patient split     ·     notebooks/context_evaluation.py",
    clip("notebooks/context_evaluation.py", "def test_rows", "return test"),
)
sub("Read each class against all other beats")
table(
    ["Measure", "Calculation", "Question answered"],
    [
        ["Sensitivity", "TP / (TP + FN)", "How many reference beats of this class were found?"],
        ["Specificity", "TN / (TN + FP)", "How often were other classes correctly rejected?"],
        ["Precision", "TP / (TP + FP)", "How often was this prediction correct?"],
        ["Class F1", "2TP / (2TP + FP + FN)", "How well are misses and false calls balanced?"],
        ["Macro F1", "Mean of four F1 scores", "How well does the model cover all four labels?"],
    ],
    [86, 130, 291],
    left=(0, 1, 2),
    z=9.6,
    rh=23,
)
note(
    "TP and TN count correct positive and negative decisions. FP counts false calls and FN counts misses. We use zero for an undefined class F1 in the four-class average. Accuracy counts all correct labels divided by all beats."
)
sub("Precision and recall across thresholds")
para(
    "For models with scores we report average precision (AP), a stepwise estimate of the area under the precision-recall curve. In descending score order, each increase in recall contributes its size times the precision at that threshold. Macro AP averages the four one-versus-rest results."
)
ap = {r["model"]: r for r in rows("report/results_context_test.csv")}
pc = {
    (r["model"], r["label"]): r["average_precision"]
    for r in rows("report/results_context_per_class.csv")
}
table(
    ["Model", "N AP", "S AP", "V AP", "F AP", "Macro AP"],
    [
        [label] + [dec(pc[key, k]) for k in "NSVF"] + [dec(ap[key]["macro_average_precision"])]
        for label, key in [
            ("RF original", "rf"),
            ("RF context", "rf_context"),
            ("SVM original", "svm"),
            ("XGBoost original", "xgb"),
            ("XGBoost context", "xgb_context"),
        ]
    ],
    [137, 65, 65, 65, 64, 96],
    hi=(1,),
    rh=21,
)
note(
    "A model can rank V beats well yet choose an unsuitable label for S. The two-stage and specialist rules return hard labels. Neither provides a single four-class ranking for AP."
)
page(
    "Test results",
    "Comparing all methods fairly",
    "Evidence    /    report/matched_baselines.csv   ·   s_preserving/comparison.csv   ·   s_specialist/results.csv",
)
para(
    "Each row covers the same 47,527 beats. Accuracy and macro F1 measure overall performance. The four recall columns show what happened to each class when the decision rule changed."
)
comparison = rows("s_preserving/comparison.csv")
byclass = rows("s_preserving/by_class.csv")
bsl = list(csv.DictReader(open(R / "report/matched_baselines.csv")))
data = [
    [r["model"], pct(r["accuracy"]), dec(r["macro_f1"])] + [pct(r["recall_" + k]) for k in "NSVF"]
    for r in bsl
]
for r in comparison:
    lab = dict(rf="RF", svm="SVM", xgb="XGBoost")[r["model"]] + " " + r["version"].lower()
    data.append(
        [lab, pct(r["accuracy"]), dec(r["macro_f1"])]
        + [
            pct(a["recall"])
            for a in byclass
            if a["model"] == r["model"] and a["version"] == r["version"]
        ]
    )
data.append(
    [
        "RF + S specialist",
        pct(spec["rf_specialist"]["accuracy"]),
        dec(spec["rf_specialist"]["macro_f1"]),
    ]
    + [pct(v[1]) for v in class_values]
)
table(
    ["Method", "Accuracy", "Macro F1", "N recall", "S recall", "V recall", "F recall"],
    data,
    [139, 70, 68, 57, 57, 57, 57],
    hi=(len(data) - 1,),
    rh=22,
    z=9.8,
)
note(
    "The highlighted row has the highest macro F1 among the nine viewer models. Notebook 02’s historical scores include record 202. The matched rerun above keeps its logistic settings and removes 202 only from evaluation."
)
sub("What accuracy hides")
para(
    "Plain logistic regression gets 92.2% correct while detecting just 43 of 1,781 S beats. Always predicting N already gives 88.7% accuracy. Balancing logistic loss raises F recall to 66.9% at the expense of thousands of additional N errors."
)
sub("Which version would we demonstrate?")
para(
    "The <b>S specialist</b> opens by default in ECG Comparison. It makes 1,769 errors, compared with 3,404 for the two-stage forest and 2,502 for the context forest. It can revise S decisions while the two-stage method keeps them fixed. Pages 13-15 explain the trade-off."
)
panel(
    "What the pooled scores hide",
    "The context forest detects only 197 of 1,781 S beats. The two-stage forest detects 1,216 and the specialist detects 1,701. On record 200, however, the specialist misses 22 of 30 S beats. Review individual recordings alongside the overall scores.",
)

page(
    "Error analysis",
    "Where the forest makes mistakes",
    "Evidence    /    s_preserving/confusion.csv   ·   s_preserving/by_class.csv",
)
para(
    "Read across a row to follow one reference class into the four predictions. Darker cells represent larger fractions of that row. Values are counts, so the two panels can also be compared directly."
)
cm = rows("s_preserving/confusion.csv")
for j, version in enumerate(["Context", "Two-stage"]):
    x = L + j * 263
    tx(x, y, version + " Random Forest", 12, "B")
    for i, k in enumerate("NSVF"):
        tx(x + 52 + 54 * i, y + 24, k, 10, "B", muted, "c")
        tx(x + 6, y + 49 + 32 * i, k, 10, "B", muted)
        a = next(
            u for u in cm if u["model"] == "rf" and u["version"] == version and u["reference"] == k
        )
        total = sum(int(a[b]) for b in "NSVF")
        for q, b in enumerate("NSVF"):
            v = int(a[b])
            fraction = v / total
            col = indigo if q == i else berry
            if fraction < 0.5:
                col = (
                    ("#B9C3FA" if q == i else "#F3C4D6")
                    if fraction > 0.1
                    else ("#EEF0F8" if not v else "#FFF0F5" if q != i else pale)
                )
            box(x + 26 + 54 * q, y + 39 + 32 * i, 52, 30, col)
            tx(
                x + 52 + 54 * q,
                y + 49 + 32 * i,
                num(v),
                10,
                "B" if i == q else "A",
                white if fraction >= 0.5 else ink,
                "c",
            )
y += 178
note(
    "Figure 2. Rows show the reference, columns the prediction. Indigo marks correct labels. Pink marks errors. Both models saw the same 21 records."
)
sub("Per-class results for the two-stage forest")
table(
    ["Class", "Support", "Correct", "Precision", "Sensitivity", "Specificity", "F1"],
    [
        [a["label"], num(a["support"]), num(a["correct"])]
        + [pct(a[k]) for k in ["precision", "recall", "specificity"]]
        + [dec(a["f1"])]
        for a in byclass
        if a["model"] == "rf" and a["version"] == "Two-stage"
    ],
    [53, 70, 70, 79, 86, 86, 61],
    hi=(1,),
)
para(
    "<b>Supraventricular beats.</b> The model finds 1,216 S beats and misses 565. Among 3,544 S calls, 2,147 actually belong to N, 178 to V and three to F. This explains how 94.9% specificity can coexist with 34.3% precision when most beats belong to other classes."
)
para(
    "<b>Ventricular beats.</b> Of 3,200 reference V beats, 2,997 are correct. The largest remaining error is V classified as S. The first stage makes this decision irreversible."
)
para(
    "<b>Fusion beats.</b> Of 387 F beats, 213 are labelled N and 73 are labelled V. The context and two-stage forests both identify just 98. The original XGBoost finds 290, but only 8.3% of its F predictions are correct."
)
page(
    "Error analysis",
    "Why the models disagree",
    "Evidence    /    s_preserving/beat_predictions.csv   ·   report/results_context_by_record.csv",
)
para(
    "The viewer compares labels from different decision rules. A mismatch between models means that they chose different classes for the same beat. To count errors, compare each prediction with the reference annotation. Even models that agree can share a mistake."
)
sub("Disagreements on the same 47,527 beats")
dd = []
for name, end in [("Original", ""), ("Two-stage", "_keep")]:
    diff = [
        (r["rf" + end] == r["reference"], r["xgb" + end] == r["reference"])
        for r in pred
        if r["rf" + end] != r["xgb" + end]
    ]
    dd.append(
        [
            name,
            num(len(diff)),
            num(diff.count((True, False))),
            num(diff.count((False, True))),
            num(diff.count((False, False))),
        ]
    )
table(
    ["RF vs XGBoost", "Differ", "RF correct", "XGBoost correct", "Both wrong"],
    dd,
    [128, 70, 90, 125, 94],
)
para(
    "The original models disagree on 10.3% of beats. On 273 of those beats both choose an incorrect class. Two-stage models disagree less often, but shared decisions alone cannot establish reliability."
)
sub("Three recordings tell very different stories")
table(
    ["Record", "True S", "RF context hits", "Two-stage hits", "Two-stage S calls"],
    [
        ["232", "1,381", "3", "879", "879"],
        ["210", "22", "8", "20", "592"],
        ["222", "209", "76", "201", "784"],
    ],
    [70, 75, 114, 108, 139],
    hi=(0,),
)
para(
    "<b>Record 232 dominates S recall.</b> It contains 77.5% of all S beats in the test set. The two-stage forest detects 876 more S beats here than the context forest. This single recording accounts for 86% of the total gain of 1,019 detections."
)
para(
    "<b>Records 210 and 222 dominate false S calls.</b> Together they contribute 572 + 583 = 1,155 false calls, almost half of all false S predictions. Looking only at recall would hide how often a reviewer would see an incorrect flag."
)
para(
    "<b>Fusion beats are even more concentrated.</b> Record 213 supplies 362 of the 387 test F beats. The apparent ability to recognize that class can depend heavily on a single waveform pattern."
)
panel(
    "The unit of uncertainty is the patient",
    "Pooling beats gives more influence to recordings that contain many examples of a class. A future evaluation should report results for each patient and resample patients together with all of their beats when estimating uncertainty.",
)
page(
    "Interpretability",
    "Which inputs matter most?",
    "Evidence    /    report/report_checks.py   ·   report/rf_permutation.csv   ·   models/random_forest_ds1.joblib",
)
para(
    "We tested the original forest by breaking the link between a beat and one group of its inputs. This asks a concrete question. If the timing or shape belongs to a different beat from the same recording, how much of the model’s performance remains?"
)
sub("Within-record permutation")
para(
    "We first reproduced the saved forest predictions in their original row order. We then shuffled the four timing columns as a unit, leaving the 39 waveform columns untouched. We repeated the experiment for waveform alone. Each shuffle stayed within a recording, preserving that patient’s distribution of inputs. We used ten paired repeats with seed 42."
)
code(
    "07    /    Shuffle one feature group at a time     ·     report/report_checks.py",
    clip(
        (R / "report/report_checks.py").read_text(),
        "for ix in groups.values()",
        "metrics = scores(test.label, rf.predict(altered))",
    ),
)
pr = list(csv.DictReader(open(R / "report/rf_permutation.csv")))
shuf = [["Unchanged", "0.538", "-", "68.3%", "90.9%", "11.1%"]]
for g in ["RR timing", "Waveform"]:
    avg = lambda field: statistics.mean(float(a[field]) for a in pr if a["group"] == g)
    shuf.append(
        [g, dec(avg("macro_f1")), dec(avg("drop_macro_f1"))]
        + [pct(avg("recall_" + k)) for k in "SVF"]
    )
table(
    ["Shuffled group", "Macro F1", "F1 loss", "S recall", "V recall", "F recall"],
    shuf,
    [132, 87, 73, 71, 72, 72],
    hi=(2,),
)
note(
    "Table values are means across shuffles. Loss is the unrounded original macro F1 minus the mean shuffled score. The repeats describe random shuffling within this test set, not variation across new patients."
)
sub("Different labels depend on different information")
para(
    "When timing is shuffled, S recall falls by 25.2 percentage points. When waveform shape is shuffled, V recall falls by 49.9 points. This suggests that relative spacing helps the forest identify S beats, while the shape of a beat is especially useful for V. The waveform shuffle produces the larger overall macro F1 loss."
)
panel(
    "What the experiment cannot establish",
    "Timing and waveform shape are related. Shuffling creates pairings that may be unusual in real ECGs. These changes describe the fitted forest’s reliance on inputs. They do not identify physiological causes or predict what would happen after retraining.",
)
page(
    "S specialist",
    "A separate decision for S",
    "Implementation    /    s_specialist/specialist.py   ·   s_specialist/train.py   ·   s_specialist/settings.json",
)
para(
    "The two-stage forest preserves 1,216 correct S calls, but it also preserves 2,328 false alarms. We tested whether a separate classifier could reject false alarms and find missed beats while protecting the existing V and F predictions."
)
sub("Training a binary classifier")
para(
    "We fitted XGBoost to distinguish S from all other beats. Only 943 of 50,969 DS1 beats belong to S. We weighted positive examples by the square root of the ratio of negatives to positives, about 7.3. The model uses 160 trees of maximum depth 4 and a learning rate of 0.05."
)
para(
    "The 46 context features describe waveform shape and timing within each recording. Eight additional features measure how short or variable nearby intervals are, how often similar intervals recur and how the current interval and the next one compare with recent timing. The local windows use up to 12 intervals on either side. The model receives 54 numeric features. We use recording IDs only to group beats and keep validation patients separate."
)
sub("When can a prediction change?")
para(
    "The original forest supplies <b>first</b>. The context forest supplies <b>other</b>, its highest scoring label among N, V and F. A score of 0.10 confirms an original S call. A new S call from N requires 0.90. If the detector rejects S, the context forest supplies the alternative. The rhythm rule below can also trigger S on eligible beats."
)
code(
    "08    /    Apply the two thresholds and protect V and F     ·     s_specialist/specialist.py",
    clip("s_specialist/specialist.py", "eligible = (first", "return np.where(eligible"),
)
sub("Why include a rhythm rule?")
para(
    "When short intervals recur for many beats, a local comparison can make them appear ordinary. We group preceding RR intervals by distance to two medians within each recording. Each group must contain at least 10% of the beats. The longer median must be at least 1.5 times the shorter one. The faster group’s interquartile range must be at most 25% of its median."
)
para(
    "The rule extends S to eligible beats in the faster group only if the original forest calls more than half of that group S and fewer than 10% of the slower group S. This can recover sustained runs. It can also spread a mistaken prediction across many beats."
)
note(
    "The decision uses future intervals and full-record statistics. It supports retrospective review of annotated recordings. Reference labels are withheld during prediction."
)

page(
    "S specialist",
    "How we chose the thresholds",
    "Evidence    /    s_specialist/validation.csv   ·   s_specialist/thresholds.csv   ·   s_specialist/results.csv",
)
para(
    "We split DS1 into four folds by recording and refitted both forests and the binary classifier for each training subset. Every beat received a prediction from models trained on other recordings. We then tested pairs of thresholds on these predictions."
)
sub("Selection criteria on DS1")
para(
    "We required S precision, S recall, accuracy and macro F1 to match or exceed the two-stage forest in every fold. Across all folds, S recall also had to reach 70% and precision had to improve. We maximized pooled S precision and broke ties by macro F1."
)
val = rows("s_specialist/validation.csv")


def pairval(f, k):
    a, b = [r[k] for r in val if r["fold"] == f]
    fn = dec if k == "macro_f1" else pct
    return fn(a) + "  /  " + fn(b)


table(
    ["DS1 fold", "S precision", "S recall", "Accuracy", "Macro F1"],
    [
        [f.title()] + [pairval(f, k) for k in ["S_precision", "S_recall", "accuracy", "macro_f1"]]
        for f in ["1", "2", "3", "4", "pooled"]
    ],
    [70, 116, 112, 108, 107],
    hi=(4,),
    rh=22,
    z=9.8,
)
note(
    "Each pair shows the two-stage forest first and the selected specialist second. The pooled row combines beat counts across folds. The same folds informed selection, so these are development results."
)
sub("How much does the rhythm rule contribute?")
para(
    "We evaluated three versions of the specialist on the same filtered DS2 cohort. Removing only the rhythm rule reduced the number of S beats detected from 1,701 to 301."
)
ab = [
    ("Two-stage forest", "rf_keep"),
    ("Two thresholds alone", "without_consensus"),
    ("One threshold + rhythm", "initial_single_threshold"),
    ("Two thresholds + rhythm", "rf_specialist"),
]
table(
    ["Decision rule", "S precision", "S recall", "Accuracy", "Macro F1", "False S"],
    [
        [lab]
        + [pct(spec[k][m]) for m in ("S_precision", "S_recall", "accuracy")]
        + [dec(spec[k]["macro_f1"]), num(spec[k]["S_false_positive"])]
        for lab, k in ab
    ],
    [153, 85, 66, 73, 74, 60],
    hi=(3,),
    rh=23,
    z=9.9,
)
panel(
    "Why keep two thresholds?",
    "A single threshold of 0.88 gave higher DS2 precision and macro F1, but lowered S recall in DS1 fold 3. The selected pair preserved recall there and met all four criteria in every fold. We inspected earlier DS2 results before refining these criteria, so an independent cohort is still needed.",
)

page(
    "S specialist",
    "Which patients drive the gain?",
    "Evidence    /    s_specialist/predictions.csv   ·   s_specialist/by_record.csv   ·   s_preserving/beat_predictions.csv",
)
para(
    "Compared with the two-stage forest, the specialist corrected <b>1,899</b> mistakes and introduced <b>264</b>. Total errors fell from 3,404 to 1,769. It retained all 3,268 existing V predictions and all 135 existing F predictions, whether correct or incorrect."
)
sub("Final confusion matrix and class metrics")
table(
    [
        "Actual",
        "Pred. N",
        "Pred. S",
        "Pred. V",
        "Pred. F",
        "Precision",
        "Recall",
        "Specificity",
        "F1",
    ],
    [
        [k]
        + [num(v) for v in counts[i]]
        + [pct(v) for v in class_values[i][:3]]
        + [dec(class_values[i][3])]
        for i, k in enumerate("NSVF")
    ],
    [54, 61, 53, 54, 51, 65, 55, 69, 44],
    hi=(1,),
    rh=24,
    z=9.5,
)
para(
    "Of 2,868 S calls, 1,701 were correct. The remaining 1,167 were 1,118 N beats, 48 V beats and one F beat. Of the 80 missed S beats, the model called 54 normal and 26 ventricular. Fusion recall remained low at 25.3%."
)
sub("Counting S beats by recording")
table(
    ["Recording", "True S", "Hits before", "Hits after", "False S before", "False S after"],
    recordrows,
    [104, 55, 76, 70, 104, 98],
    hi=(0, 4),
    rh=23,
    z=10,
)
note(
    "Before and after refer to the two-stage forest and the specialist. The first three recordings are examples. The fourth row includes 200 and 222 and excludes 232."
)
panel(
    "One recording changes the conclusion",
    "Record 232 contains 77.5% of all reference S beats. The specialist found 499 more S beats there, exceeding the net gain of 485. On the other 20 recordings combined, recall fell from <b>84.25% to 80.75%</b>. On 200 the model reduced false alarms at the cost of 20 additional misses. On 222 it added 150 false alarms with no increase in detections.",
)
para(
    "A new patient may have a different mix of intervals and beat shapes. The aggregate gain warrants further testing, especially on patients with few S beats. A useful follow-up would report per-patient recall and false alarms at a prespecified operating point."
)


page(
    "Demonstrator",
    "Inspecting a beat in the viewer",
    "Trace source    /    MIT-BIH record 200 [1]   ·   demo/README.md   ·   s_preserving/README.md",
)
para(
    "<b>ECG Explorer</b> shows six models, including the S specialist. <b>ECG Comparison</b> adds the three two-stage versions. Both run offline after generation. Open <b>Find beat</b> in the comparison viewer to inspect these examples from record 200."
)
for b, title, ex in zip(
    beats,
    [
        "A corrected SVM prediction",
        "An S beat lost by the specialist",
        "A false alarm removed by the specialist",
    ],
    [
        "Reference V. Original SVM predicts N. Two-stage SVM predicts V.",
        "Reference S. Two-stage RF predicts S. The specialist predicts N and misses this beat.",
        "Reference N. Two-stage RF predicts S. The specialist correctly predicts N.",
    ],
):
    tx(L, y, f"Beat {b['beat']}     /     {b['time_s']:.3f} s", 10.7, "B", indigo)
    tx(W - L, y, title, 10.7, "B", ink, "r")
    y += 19
    graph(b["trace"], L, y, D, 74)
    line(L + D / 2, y, L + D / 2, y + 74, berry, 1)
    y += 82
    tx(L, y, ex, 10.4, "A", body)
    y += 29
note(
    "Figure 3. Five seconds of MLII per strip. The vertical marker locates the reference sample. Traces share the same display scale. The viewer also reports the intervals on either side of each beat."
)
sub("A short demonstration for the defense")
para(
    "Select <b>Both labels</b> and compare the reference with the selected prediction. Use <b>Play</b> or the arrow keys to move along the recording. <b>Next error</b> jumps to an incorrect prediction. In <b>Performance</b>, switch from one record to all 21 and click a nonzero confusion cell to inspect a matching example."
)
para(
    "Use <b>Export CSV</b> to check a timestamp, adjacent intervals and each model’s label. The accompanying 50-second video illustrates the three examples with the original signals and saved predictions."
)
page(
    "Demonstrator",
    "Light, dark and system themes",
    "Interface    /    demo/viewer.css   ·   demo/signal.js   ·   demo/test_theme.cjs   ·   s_preserving/comparison.js",
)
para(
    "Both viewers use the same theme control in the top right. <b>System</b> follows the device preference, including changes while the page is open. <b>Light</b> and <b>Dark</b> override it. The browser remembers a choice when local storage is available. With storage blocked, the control still works for the current session."
)
css = (R / "demo/viewer.css").read_text()
themes = [
    dict(re.findall(r"--([\w-]+): (#[0-9a-fA-F]{6});", s))
    for s in re.findall(r":root[^{]*\{([^}]+)", css)[:2]
]
for j, (title, colors) in enumerate(zip(["Light", "Dark"], themes)):
    x = L + j * (D / 2 + 5)
    w = D / 2 - 5
    box(x, y, w, 154, colors["page"])
    box(x + 1, y + 1, w - 2, 152, colors["surface"])
    tx(x + 11, y + 11, title, 11, "B", colors["ink"])
    tx(x + w - 11, y + 12, "Record 200    /    Beat 295", 9, "A", colors["muted"], "r")
    for i in range(21):
        line(
            x + 12 + i * (w - 24) / 20,
            y + 35,
            x + 12 + i * (w - 24) / 20,
            y + 111,
            colors["major"] if i % 5 == 0 else colors["minor"],
            0.5,
        )
    for i in range(9):
        line(
            x + 12,
            y + 35 + i * 9.5,
            x + w - 12,
            y + 35 + i * 9.5,
            colors["major"] if i % 4 == 0 else colors["minor"],
            0.5,
        )
    tr = beats[1]["trace"][540:1260]
    wave = c.beginPath()
    for i, v in enumerate(tr):
        (wave.moveTo if not i else wave.lineTo)(
            x + 12 + (w - 24) * i / (len(tr) - 1), H - y - 80 + v * 32
        )
    c.setStrokeColor(HexColor(colors["trace"]))
    c.setLineWidth(0.9)
    c.drawPath(wave)
    for i, k in enumerate("nsvf"):
        bx = x + 12 + i * 27
        box(bx, y + 121, 21, 20, colors[k + "-bg"])
        tx(bx + 10.5, y + 126, k.upper(), 10, "B", colors[k], "c")
    tx(x + w - 12, y + 126, "Mismatch", 9.5, "B", colors["berry"], "r")
y += 163
note(
    "Figure 4. The same two seconds of lead MLII rendered with the two viewer palettes. The sample labels illustrate the four class colors. Letter codes keep the classes distinguishable without relying on hue."
)
sub("What happens on a theme change?")
para(
    "The page sets the preferred theme before drawing the ECG. The shared JavaScript reads the new colors from CSS, redraws the waveform, overview and selected beat, and keeps the recording, model and time window unchanged."
)
code(
    "09    /    Respond to a device preference change     ·     demo/signal.js",
    clip("demo/signal.js", 'media.addEventListener("change"', "});"),
)
sub("Checks for the offline demonstration")
para(
    "The theme tests simulate a change in system preference, manual overrides and blocked storage. We also checked the mobile layout at 360 pixels wide. The trace-to-background contrast ratios are approximately 15.4 to 1 in light mode and 12.5 to 1 in dark mode."
)
panel(
    "Verify the selected population",
    "In Performance, select the S specialist and compare all 21 recordings with record 200. S recall changes from 95.5% to 26.7%. The all-record view also reports recall without the recording containing the most S beats. Export CSV includes the specialist in its final column.",
)


page(
    "Discussion",
    "What we can conclude",
    "Scope    /    Educational prototype   ·   MIT-BIH Arrhythmia Database v1.0.0 [1, 2]   ·   Study limitations",
)
panel(
    "Answer to the research question",
    "A random split lets the model see the same patient’s rhythm and morphology during training. Removing overlap alone left macro F1 at 0.842. Holding out entire recordings lowered it to 0.484. The difference is consistent with patient-specific patterns and rare classes concentrated in a few records.",
)
sub("What the experiment establishes")
para(
    "The S specialist achieved the highest pooled macro F1 among the nine viewer models. It cut false S calls from 2,328 to 1,167 and missed 80 S beats instead of 565. The improvement came mainly from the recording-level rule on record 232. Without the rhythm rule the specialist missed most S beats, and the combined method still missed most fusion beats."
)
sub("Limits on generalization")
para(
    "<b>Repeated evaluation.</b> DS1 supplied all training labels and threshold selection folds. Earlier DS2 results influenced both the rhythm rule and the revised selection criteria. This repeated use of test results makes the reported improvement exploratory. We need new patients to measure generalization."
)
para(
    "<b>Representativeness.</b> These recordings come from a Boston hospital in 1975-1979 [1, 2]. Some were chosen to enrich uncommon rhythms. The sample, equipment, lead selection and exclusion of paced cases limit transfer to other settings. We have no evidence of equal error rates across demographic groups."
)
para(
    "<b>Offline information.</b> We rely on annotated beat locations, a subsequent interval and, for context models, a complete recording. The analysis does not measure missed peak detections, streaming latency, clinical outcomes or time to onset."
)
sub("Responsible use and next steps")
para(
    "MIT-BIH v1.0.0 is distributed under the Open Data Commons Attribution License 1.0 [1]. We credit the database in the report and demo, use record numbers and exclude raw data and generated viewers from Git. Those HTML files contain signal data. We use public recordings only and make no attempt to identify individuals."
)
para(
    "For a confirmatory study, freeze the full pipeline and selection criteria before seeing new patients. Evaluate an independent cohort, report patient-level uncertainty and compare false calls at fixed S sensitivity. For a streaming study, replace future information with past-only features and evaluate peak detection separately."
)
page(
    "Reproducibility",
    "Rebuilding the project",
    "Environment    /    requirements.txt   ·   README.md   ·   demo/README.md   ·   s_preserving/README.md",
)
para(
    "Start in the repository root. The pinned environment uses Python 3.12, NumPy, pandas, WFDB, scikit-learn, XGBoost, Matplotlib, JupyterLab and ipywidgets. On macOS, install a matching OpenMP runtime if XGBoost reports a missing libomp library."
)
code(
    "A    /    Create the environment on macOS or Linux",
    """python3.12 -m venv ../mlst-venv
source ../mlst-venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab""",
)
para(
    "<b>Prepare the data.</b> In JupyterLab, run notebook 01 to download the recordings and create data/processed/beats.csv. Confirm 100,630 rows across 44 recordings. With the committed models and predictions, you can go directly to the viewer builds in block C."
)
para(
    "<b>Repeat training.</b> Run 02 for the historical baselines, 03 and 04 for the forest and split comparison, then 06 and 07 for SVM and XGBoost. Run 05, 08 and 09 for errors, the audit and visualization. Skip Colab-only setup cells locally. Run the commands below from a shell with the same environment active."
)
code(
    "B    /    Refit the context models, two-stage methods and S specialist",
    """python notebooks/train_context.py
python s_preserving/train_preserving.py
python s_preserving/evaluate.py
python s_specialist/train.py
python s_specialist/evaluate_s.py""",
)
code(
    "C    /    Build both viewers, refresh the evidence and run tests",
    """python demo/build_viewer.py --report
python s_preserving/build_comparison.py
python report/report_checks.py
python -m unittest discover -s demo
python -m unittest discover -s notebooks
python -m unittest discover -s s_preserving
python -m unittest discover -s s_specialist""",
)
para(
    "Open <b>demo/ECG_Viewer.html</b> or <b>s_preserving/ECG_Comparison.html</b>. Both contain 47,527 aligned test beats. All 23 Python tests passed. A second training run reproduced every saved specialist prediction. Run <b>node demo/test_theme.cjs</b> to check both theme controls."
)
note(
    "Load only trusted models. The two-stage method uses frozen copies in s_preserving/first_stage. Match their fingerprints to the original models before repeating the comparison."
)
url(
    L,
    y,
    "GitHub    /    vanesaibrulj/mlst-ecg-project    /    methods, tests and saved predictions",
    "https://github.com/vanesaibrulj/mlst-ecg-project/tree/main",
)
y += 19
page(
    "References",
    "Sources and project evidence",
    "MLST   /   Project 16   ·   Early Detection of Cardiac Arrhythmias from ECG Signals   ·   2026/2027",
)
refs = [
    (
        "Moody GB, Mark RG. MIT-BIH Arrhythmia Database, version 1.0.0. PhysioNet (2005). Source of all ECG signals and reference annotations.",
        "PhysioNet dataset and license",
        "https://physionet.org/content/mitdb/1.0.0/",
    ),
    (
        "PhysioNet. MIT-BIH Arrhythmia Database Directory. Introduction, recording selection, annotation procedures and the patient shared by records 201 and 202.",
        "MIT-BIH directory",
        "https://physionet.org/physiobank/database/html/mitdbdir/intro.htm",
    ),
    (
        "Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine 20(3), 45-50 (2001).",
        "10.1109/51.932724",
        "https://doi.org/10.1109/51.932724",
    ),
    (
        "Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23), e215-e220 (2000).",
        "10.1161/01.CIR.101.23.e215",
        "https://doi.org/10.1161/01.CIR.101.23.e215",
    ),
    (
        "de Chazal P, O’Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Transactions on Biomedical Engineering 51(7), 1196-1206 (2004).",
        "PubMed 15248536",
        "https://pubmed.ncbi.nlm.nih.gov/15248536/",
    ),
    (
        "Llamedo M, Martínez JP. Heartbeat classification using feature selection driven by database generalization criteria. IEEE Transactions on Biomedical Engineering 58(3), 616-625 (2011).",
        "10.1109/TBME.2010.2068048",
        "https://doi.org/10.1109/TBME.2010.2068048",
    ),
    (
        "Luz EJS et al. ECG-based heartbeat classification for arrhythmia detection: a survey. Computer Methods and Programs in Biomedicine 127, 144-164 (2016).",
        "10.1016/j.cmpb.2015.12.008",
        "https://doi.org/10.1016/j.cmpb.2015.12.008",
    ),
    (
        "Hannun AY et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. Nature Medicine 25, 65-69 (2019).",
        "PubMed 30617320",
        "https://pubmed.ncbi.nlm.nih.gov/30617320/",
    ),
]
for i, (s, lab, link) in enumerate(refs):
    tx(L, y + 1, "[%d]" % (i + 1), 11, "B", indigo)
    para(s, 10.65, 14.1, body, 4, 28, D - 28)
    url(L + 28, y, lab, link)
    y += 21
sub("Project contributions")
para(
    "<b>Vanesa Ibrulj</b> prepared the data, baselines, error analysis and notebook visualization. <b>Lamija Imširović</b> developed the forest, split comparisons, viewers and two-stage experiments. <b>Tajra Halilović</b> developed the SVM, XGBoost and methodology audit.",
    10.7,
    14.3,
)
note(
    "The report directory indexes the source tables and analysis notes. The course assignment is Project 16 in MLST_List_Of_Projects_2026_2027.pdf, page 17."
)
finish()
c.save()

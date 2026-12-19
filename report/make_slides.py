"""3-minute video deck (solo: ~1 slide per minute + title). Figure-first, text mostly in titles,
script in presenter notes. Re-run after new results: main_exp/.venv/bin/python report/make_slides.py
Output: report/slides.pptx"""
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

R = Path(__file__).resolve().parents[1]
FIG = R / "report" / "figs"
INK, INK2 = RGBColor(0x19, 0x19, 0x19), RGBColor(0x66, 0x66, 0x66)
FAM = {"local": "257DE0", "pc": "F47230", "mgpt": "00B894", "cpgpt": "6A4CE2", "other": "8C8C8C"}
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def text(slide, s, x, y, w, h, size, bold=False, color=INK, align=PP_ALIGN.LEFT, name=None):
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
        r.font.color.rgb = color
    return tb


def title(slide, s):
    text(slide, s, Inches(0.6), Inches(0.35), W - Inches(1.2), Inches(1.0), 32, bold=True, name="Title")


def picture(slide, path, max_w, max_h, top):
    """Add an image scaled to fit max_w x max_h, centered horizontally, at `top`."""
    pic = slide.shapes.add_picture(str(path), 0, top)
    sc = min(max_w / pic.width, max_h / pic.height)
    pic.width, pic.height = int(pic.width * sc), int(pic.height * sc)
    pic.left = int((W - pic.width) / 2)
    return pic


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


# 1 ---------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
text(s, "Predicting tumor gene expression\nfrom DNA methylation", Inches(0.8), Inches(2.0), Inches(11.5),
     Inches(2.0), 44, bold=True, name="Title")
text(s, "Local models, global components and methylation foundation models", Inches(0.8), Inches(4.1),
     Inches(11.5), Inches(0.6), 22, color=INK2)
text(s, "Jack Lee  ·  Machine Learning for Functional Genomics  ·  Columbia University", Inches(0.8),
     Inches(5.4), Inches(11.5), Inches(0.5), 16, color=INK2)
notes(s, "Hi, I'm Jack Lee [program/year]. My project asks how well DNA methylation predicts gene "
         "expression in breast tumors, and whether methylation foundation models help.")

# 2 ---------------------------------------------------------------- problem + data
s = prs.slides.add_slide(BLANK)
title(s, "Can a tumor's methylation tell us which genes it expresses?")
stats = [("873", "TCGA breast samples\n(783 tumors, 85 normals)"), ("395,505", "CpG sites\n(450K array)"),
         ("13,982", "genes to predict\n(RNA-seq)")]
for i, (big, small) in enumerate(stats):
    x = Inches(0.8 + i * 4.1)
    text(s, big, x, Inches(2.2), Inches(3.8), Inches(1.2), 60, bold=True, color=RGBColor(0x25, 0x7D, 0xE0))
    text(s, small, x, Inches(3.5), Inches(3.8), Inches(1.0), 18, color=INK2)
text(s, "Split by patient: train 612 · validation 87 · test 174 (never used for any choice)",
     Inches(0.8), Inches(5.4), Inches(11.5), Inches(0.6), 18, color=INK)
notes(s, "Methylation is linked to expression, but the link depends on where the CpG is, and in tumors "
         "much of the signal is far from the gene. If methylation predicts expression well, we could "
         "infer what a tumor is doing from cell-free DNA. I use paired methylation and RNA-seq from "
         "TCGA breast cancer. All models are trained and scored on the same patient-grouped split, so a "
         "patient's tumor and normal sample never straddle train and test.")

# 3 ---------------------------------------------------------------- methods
s = prs.slides.add_slide(BLANK)
title(s, "Four ways to turn methylation into expression, one test set")
picture(s, FIG / "fig1_overview.png", W - Inches(1.2), Inches(5.6), Inches(1.5))
notes(s, "Blue: the existing local approach, geneEXPLORE, an elastic net per gene on CpGs within 10 Mb; "
         "and DeepMethyGene, a CNN. Orange: a simple global baseline, the top principal components of "
         "all CpGs. Green and purple: two methylation foundation models, MethylGPT and CpGPT, pretrained "
         "on about 150 thousand profiles. I use their sample embeddings frozen, and I also fine-tune the "
         "small CpGPT model end to end. Every representation feeds a ridge, MLP or linear head, and "
         "everything is scored as per-gene R squared on the same 174 held-out samples.")

# 4 ---------------------------------------------------------------- main result (native chart)
s = prs.slides.add_slide(BLANK)
title(s, "500 global PCs match the local model; frozen foundation models fall short")
summ = pd.read_csv(R / "main_exp/compare/summary.tsv", sep="\t").set_index("model")
rows = [("enet", "Elastic net (local, geneEXPLORE)", "local"), ("all_train_pc500:ridge", "500 PCs + ridge", "pc"),
        ("all_train_pc50:ridge", "50 PCs + ridge", "pc"), ("mgpt_factors:ridge", "MethylGPT + ridge", "mgpt"),
        ("cpgpt2m_ft:linear", "CpGPT2M fine-tuned", "cpgpt"), ("cpgpt2m_frozen:mlp", "CpGPT2M frozen + MLP", "cpgpt"),
        ("cpgpt100m:mlp", "CpGPT100M frozen + MLP", "cpgpt")]
rows = [r for r in rows if r[0] in summ.index][::-1]  # bar charts draw bottom-up
cd = CategoryChartData()
cd.categories = [r[1] for r in rows]
cd.add_series("mean test R²", [round(float(summ.loc[r[0], "mean"]), 3) for r in rows])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.4), Inches(8.4), Inches(5.6), cd)
gf.name = "Main result chart"
ch = gf.chart
ch.has_legend = False
ch.font.size, ch.font.name = Pt(14), FONT
pl = ch.plots[0]
pl.gap_width = 45
pl.has_data_labels = True
pl.data_labels.number_format, pl.data_labels.number_format_is_linked = "0.000", False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(14)
for i, r in enumerate(rows):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = RGBColor.from_string(FAM[r[2]])
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 0.5, 0
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE5, 0xE5)
va.tick_labels.font.size = Pt(12)
va.has_title = True
va.axis_title.text_frame.text = "mean test R² over 13,982 genes"
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.category_axis.tick_labels.font.size = Pt(14)
text(s, "DeepMethyGene, scored on\nheld-out samples:", Inches(9.4), Inches(2.0), Inches(3.5), Inches(0.9), 16, color=INK2)
text(s, "0.366", Inches(9.4), Inches(2.9), Inches(3.5), Inches(1.0), 54, bold=True, color=RGBColor(0x8C, 0x8C, 0x8C))
text(s, "vs 0.632 published, which\nreused test folds in training\n(elastic net 0.449, same 100 genes)",
     Inches(9.4), Inches(4.0), Inches(3.6), Inches(1.5), 16, color=INK2)
notes(s, "First, DeepMethyGene: its published accuracy comes from carrying model weights across "
         "cross-validation folds, so it had already seen the test samples. On truly held-out samples it "
         "is below the elastic net on 87 of 100 genes. On all 13,982 genes, 500 principal components with "
         "ridge match the per-gene local elastic net. MethylGPT embeddings are clearly worse, even though "
         "PCs of the same CpGs are not, so the pretrained compression loses expression information. That holds even though MethylGPT was pretrained on the methylation profiles of almost all our test samples. "
         "CpGPT's frozen embeddings are worse still. Fine-tuning the small CpGPT model end to end on the 5,000 most variable CpGs helps, from 0.21 to 0.27, but that only matches ten principal components.")

# 5 ---------------------------------------------------------------- per-gene
s = prs.slides.add_slide(BLANK)
title(s, "Local model wins when the signal is near the gene, global PCs when it is far")
picture(s, FIG / "slide_distance.png", Inches(8.6), Inches(5.4), Inches(1.5))
notes(s, "Per gene, the two approaches differ by more than 0.05 on about half the genes. What decides it "
         "is where the most expression-correlated CpG sits: within 10 kb of the gene, the local model is "
         "better; megabases away, global components are better. Genes with large tumor-versus-normal or "
         "purity-linked expression also favor global models. Takeaway: local and global signals are "
         "complementary, frozen foundation-model embeddings don't add to them, and a model combining "
         "PCs with each gene's local window is the natural next step. Thanks.")

out = R / "report" / "slides.pptx"
prs.save(out)
# bounds check: nothing may extend past the slide
for i, sl in enumerate(prs.slides, 1):
    for sh in sl.shapes:
        assert sh.left >= 0 and sh.top >= 0 and sh.left + sh.width <= W and sh.top + sh.height <= H, (i, sh.name)
print("wrote", out)

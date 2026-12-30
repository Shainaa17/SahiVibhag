import os
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path("UCS551_SahiVibhag")
PROC = ROOT / "02_processed_dataset"
TABLES = ROOT / "08_experimental_results" / "tables"
FIGS = ROOT / "08_experimental_results" / "figures"
OUT_PDF = ROOT / "09_project_report" / "SahiVibhag_Final_Report.pdf"

NAVY = colors.HexColor("#1f4e79")
SLATE = colors.HexColor("#2e86ab")
LIGHT_BG = colors.HexColor("#f2f6fa")
ALT_ROW = colors.HexColor("#f7fafc")
BORDER = colors.HexColor("#c9d6e2")
TEXT = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")


class ReportDoc(SimpleDocTemplate):
    def __init__(self, filename, **kwargs):
        super().__init__(filename, **kwargs)
        self.toc_entries = []

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            if style_name in ("H1", "H2"):
                text = flowable.getPlainText()
                level = 0 if style_name == "H1" else 1
                self.notify("TOCEntry", (level, text, self.page))


def make_styles():
    base = getSampleStyleSheet()
    styles = {}
    styles["TitleBig"] = ParagraphStyle(
        "TitleBig", parent=base["Title"], fontName="Helvetica-Bold", fontSize=24,
        leading=30, textColor=NAVY, alignment=TA_CENTER, spaceAfter=10
    )
    styles["Subtitle"] = ParagraphStyle(
        "Subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=12.5,
        leading=17, textColor=SLATE, alignment=TA_CENTER, spaceAfter=6
    )
    styles["Meta"] = ParagraphStyle(
        "Meta", parent=base["Normal"], fontName="Helvetica", fontSize=10,
        leading=14, textColor=MUTED, alignment=TA_CENTER, spaceAfter=4
    )
    styles["H1"] = ParagraphStyle(
        "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=14.5,
        leading=19, textColor=NAVY, spaceBefore=14, spaceAfter=6, keepWithNext=True
    )
    styles["H2"] = ParagraphStyle(
        "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
        leading=15, textColor=SLATE, spaceBefore=10, spaceAfter=4, keepWithNext=True
    )
    styles["Body"] = ParagraphStyle(
        "Body", parent=base["Normal"], fontName="Helvetica", fontSize=9.2,
        leading=13.2, textColor=TEXT, alignment=TA_JUSTIFY, spaceAfter=5
    )
    styles["Bullet"] = ParagraphStyle(
        "Bullet", parent=styles["Body"], leftIndent=14, firstLineIndent=-8, spaceAfter=3
    )
    styles["Caption"] = ParagraphStyle(
        "Caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.3,
        leading=11.2, textColor=MUTED, alignment=TA_LEFT, spaceBefore=3, spaceAfter=8
    )
    styles["TableTitle"] = ParagraphStyle(
        "TableTitle", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=9.0,
        leading=12, textColor=NAVY, spaceBefore=6, spaceAfter=3, keepWithNext=True
    )
    styles["Cell"] = ParagraphStyle(
        "Cell", parent=base["Normal"], fontName="Helvetica", fontSize=7.0,
        leading=8.8, textColor=TEXT, alignment=TA_LEFT
    )
    styles["CellH"] = ParagraphStyle(
        "CellH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.0,
        leading=8.8, textColor=colors.white, alignment=TA_LEFT
    )
    styles["TOCH1"] = ParagraphStyle(
        "TOCH1", fontName="Helvetica-Bold", fontSize=10, leading=15, textColor=NAVY, leftIndent=0, spaceBefore=2
    )
    styles["TOCH2"] = ParagraphStyle(
        "TOCH2", fontName="Helvetica", fontSize=8.8, leading=12.5, textColor=TEXT, leftIndent=16
    )
    return styles


def header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.65 * inch, A4[1] - 0.55 * inch, A4[0] - 0.65 * inch, A4[1] - 0.55 * inch)
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.65 * inch, A4[1] - 0.46 * inch, "SahiVibhag — UCS551: Conversational AI Mini-Project Report")
        canvas.drawRightString(A4[0] - 0.65 * inch, A4[1] - 0.46 * inch, "Hindi & Punjabi Ministry Classification")
        canvas.line(0.65 * inch, 0.55 * inch, A4[0] - 0.65 * inch, 0.55 * inch)
        canvas.drawString(0.65 * inch, 0.38 * inch, "Data source: Press Information Bureau (PIB), Government of India")
        canvas.drawRightString(A4[0] - 0.65 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def make_table(df, styles, col_widths=None, max_width=6.95 * inch, font_size=6.8):
    c_style = ParagraphStyle("TCell", parent=styles["Cell"], fontSize=font_size, leading=font_size + 2.0)
    h_style = ParagraphStyle("TCHell", parent=styles["CellH"], fontSize=font_size, leading=font_size + 2.0)
    cols = list(df.columns)
    data = [[Paragraph(str(c).replace("_", " "), h_style) for c in cols]]
    for _, row in df.iterrows():
        data.append([Paragraph(str(row[c]), c_style) for c in cols])

    if col_widths is None:
        lengths = []
        for c in cols:
            m = max([len(str(c))] + [len(str(v)) for v in df[c].head(30)])
            lengths.append(min(max(m, 6), 28))
        tot = sum(lengths)
        col_widths = [max_width * (l / tot) for l in lengths]

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return tbl


def add_table(story, title, df, obs, styles, font_size=6.8, col_widths=None):
    block = [
        Paragraph(title, styles["TableTitle"]),
        make_table(df, styles, col_widths=col_widths, font_size=font_size),
        Paragraph(f"<b>Observation:</b> {obs}", styles["Caption"]),
    ]
    story.append(KeepTogether(block))


def add_fig(story, path, width_in, caption, styles):
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w_px, h_px = im.size
    w_pt = width_in * inch
    h_pt = w_pt * (h_px / w_px)
    max_h = 4.35 * inch
    if h_pt > max_h:
        scale = max_h / h_pt
        w_pt *= scale
        h_pt = max_h
    img = Image(str(path), width=w_pt, height=h_pt)
    img.hAlign = "CENTER"
    story.append(KeepTogether([
        Spacer(1, 4),
        img,
        Paragraph(caption, styles["Caption"]),
    ]))


def build_pdf():
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    styles = make_styles()

    clean_df = pd.read_csv(TABLES / "cleaning_summary.csv")
    dist_df = pd.read_csv(TABLES / "dataset_summary.csv")
    feat_df = pd.read_csv(TABLES / "feature_comparison.csv")
    sel_df = pd.read_csv(TABLES / "selection_comparison.csv")
    ml_df = pd.read_csv(TABLES / "ml_models_results.csv")
    ml_disp = ml_df.drop(columns=["best_params"])
    grad_df = pd.read_csv(TABLES / "gradient_check.csv")
    opt_df = pd.read_csv(TABLES / "optimizer_comparison.csv")
    act_df = pd.read_csv(TABLES / "activation_comparison.csv")
    sweep_df = pd.read_csv(TABLES / "hyperparam_sweeps.csv")
    rs_df = pd.read_csv(TABLES / "random_search_30_trials.csv")
    reg_df = pd.read_csv(TABLES / "regularization_comparison.csv")
    lb_df = pd.read_csv(TABLES / "final_leaderboard.csv")
    extra_df = pd.read_csv(TABLES / "extra_experiments.csv")
    err_df = pd.read_csv(TABLES / "error_analysis_ml.csv").head(12).copy()
    err_df = err_df[["prid", "true_class", "pred_class", "source_url"]]

    hi_df = pd.read_csv(PROC / "hindi_processed.csv")
    pa_df = pd.read_csv(PROC / "punjabi_processed.csv")

    len_stats = pd.DataFrame([
        {
            "metric": "word_len (before stopwords)",
            "mean": round(float(hi_df["word_len"].mean()), 2),
            "median": round(float(hi_df["word_len"].median()), 2),
            "std": round(float(hi_df["word_len"].std()), 2),
            "min": int(hi_df["word_len"].min()),
            "max": int(hi_df["word_len"].max()),
        },
        {
            "metric": "tok_len_nostop (after stopwords)",
            "mean": round(float(hi_df["tok_len_nostop"].mean()), 2),
            "median": round(float(hi_df["tok_len_nostop"].median()), 2),
            "std": round(float(hi_df["tok_len_nostop"].std()), 2),
            "min": int(hi_df["tok_len_nostop"].min()),
            "max": int(hi_df["tok_len_nostop"].max()),
        },
        {
            "metric": "char_len",
            "mean": round(float(hi_df["char_len"].mean()), 2),
            "median": round(float(hi_df["char_len"].median()), 2),
            "std": round(float(hi_df["char_len"].std()), 2),
            "min": int(hi_df["char_len"].min()),
            "max": int(hi_df["char_len"].max()),
        },
    ])

    date_audit = pd.DataFrame([
        {
            "dataset_split": "Hindi Train",
            "count": int((hi_df["split"] == "train").sum()),
            "pub_date_min": str(hi_df[hi_df["split"] == "train"]["pub_date"].min()),
            "pub_date_max": str(hi_df[hi_df["split"] == "train"]["pub_date"].max()),
            "scraped_utc_window": "2026-12-27 18:28–19:19",
        },
        {
            "dataset_split": "Hindi Val",
            "count": int((hi_df["split"] == "val").sum()),
            "pub_date_min": str(hi_df[hi_df["split"] == "val"]["pub_date"].min()),
            "pub_date_max": str(hi_df[hi_df["split"] == "val"]["pub_date"].max()),
            "scraped_utc_window": "2026-12-27 18:28–19:19",
        },
        {
            "dataset_split": "Hindi Test",
            "count": int((hi_df["split"] == "test").sum()),
            "pub_date_min": str(hi_df[hi_df["split"] == "test"]["pub_date"].min()),
            "pub_date_max": str(hi_df[hi_df["split"] == "test"]["pub_date"].max()),
            "scraped_utc_window": "2026-12-27 18:28–19:19",
        },
        {
            "dataset_split": "Punjabi Zero-Shot",
            "count": len(pa_df),
            "pub_date_min": str(pa_df["pub_date"].min()),
            "pub_date_max": str(pa_df["pub_date"].max()),
            "scraped_utc_window": "2026-12-27 (Task-99)",
        },
    ])

    doc = ReportDoc(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.70 * inch,
        bottomMargin=0.70 * inch,
        title="SahiVibhag — UCS551 Final Project Report",
        author="Shaina Gera, Ayush Goenka",
    )

    story = []

    story.append(Spacer(1, 1.35 * inch))
    story.append(Paragraph("UCS551: CONVERSATIONAL AI — ACCELERATED DATA SCIENCE", styles["Meta"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(HRFlowable(width="60%", thickness=1.5, color=SLATE, spaceAfter=18, spaceBefore=4))
    story.append(Paragraph("SahiVibhag", styles["TitleBig"]))
    story.append(Paragraph("Hindi & Punjabi Government of India Ministry Classification<br/>Using Traditional Machine Learning and a Scratch NumPy Deep Neural Network", styles["Subtitle"]))
    story.append(HRFlowable(width="60%", thickness=1.5, color=SLATE, spaceBefore=18, spaceAfter=28))

    meta_tbl = Table([
        ["Course", "UCS551: Conversational AI — Accelerated Data Science (Mini-Project)"],
        ["Authors / Repo", "Shaina Gera, Ayush Goenka | https://github.com/Shainaa17/SahiVibhag"],
        ["Data Source", "Press Information Bureau (PIB), Government of India (pib.gov.in)"],
        ["Dataset Size", "1,405 Hindi releases (Train/Val/Test) + 316 Punjabi (Zero-Shot Eval)"],
        ["Target Classes", "8 Ministries: Agriculture, Health, Railways, Education, Finance, Road Transport, Rural Development, Labour"],
        ["Report Date", "28 December 2026"],
    ], colWidths=[1.5 * inch, 5.1 * inch])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 0.85 * inch))
    story.append(Paragraph("This report documents an end-to-end, reproducible NLP classification pipeline built strictly from verified experimental outputs, saved CSV tables, executed notebooks, and original 300-dpi figures.", styles["Meta"]))
    story.append(PageBreak())

    story.append(Paragraph("Table of Contents", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BORDER, spaceAfter=8))
    toc = TableOfContents()
    toc.levelStyles = [styles["TOCH1"], styles["TOCH2"]]
    story.append(toc)
    story.append(PageBreak())

    story.append(Paragraph("1. Executive Summary", styles["H1"]))
    story.append(Paragraph(
        "<b>SahiVibhag</b> addresses real-world automated routing of short Hindi and Punjabi government communications into eight "
        "Government of India ministries: <i>Agriculture, Health, Railways, Education, Finance, Road Transport, Rural Development,</i> and <i>Labour</i>. "
        "All records were collected directly from the Press Information Bureau (PIB) portal (<b>pib.gov.in</b>) and labeled from PIB's authoritative "
        "ministry subheading (<code>#MinistryName</code>). After cleaning, deduplication, and cross-split leakage filtering, the final dataset comprises "
        "<b>1,405 Hindi releases</b> partitioned temporally into 897 training (2023–2025), 249 validation (Jan–Jun 2026), and 259 test (Jul–Dec 2026) documents, "
        "plus <b>316 Punjabi releases</b> reserved exclusively for <i>zero-shot cross-lingual evaluation</i> (no Punjabi samples are used during training or tuning).",
        styles["Body"]
    ))
    story.append(Paragraph(
        "Across six tuned traditional machine learning classifiers and a pure-NumPy Deep Neural Network (DNN) trained with six optimization algorithms implemented "
        "from scratch, <b>Naive Bayes (ComplementNB)</b> achieved the highest independent test Macro F1 of <b>0.9458</b> (Accuracy <b>0.9459</b>, ROC-AUC <b>0.9963</b>) "
        "in 0.328 s. Among scratch NumPy DNN configurations, controlled <b>RMSProp</b> reached <b>0.8983</b> Macro F1 (ROC-AUC <b>0.9905</b>), while adding "
        "<b>Inverted Dropout (0.4)</b> pushed test Macro F1 to <b>0.9142</b>. The report also documents an honest comparison of activation functions, "
        "hyperparameter sweeps, overfitting and underfitting evidence, minister-name masking, and Gurmukhi-to-Devanagari zero-shot transfer.",
        styles["Body"]
    ))
    add_fig(
        story, FIGS / "01_pipeline_diagram.png", 6.75,
        "Figure 1: SahiVibhag end-to-end pipeline diagram. All vectorizers, feature selectors, scalers, and models are fitted strictly on the Hindi training split (2023–2025) to prevent temporal and lexical leakage.",
        styles
    )

    story.append(Paragraph("2. Data Collection, Compliance & Privacy (Task 1)", styles["H1"]))
    story.append(Paragraph("2.1 Source, Scraping Methodology & Annotation", styles["H2"]))
    story.append(Paragraph(
        "Data was collected solely from <b>https://www.pib.gov.in/</b> using Python <code>requests</code> and <code>BeautifulSoup4</code>, "
        "handling ASP.NET ViewState postbacks across the ministry, year, and month dropdowns for Hindi (<code>reg=3, lang=2</code>) and Punjabi "
        "(<code>reg=17, lang=6</code>). The scraper enforced a polite <b>1.5 s delay</b> between requests, local HTML caching, and resumable state tracking, "
        "yielding 1,422 Hindi releases (from 5,778 indexed links) and 318 Punjabi releases (from 877 indexed links) with <b>0 fetch errors</b>. "
        "Ground-truth ministry labels were extracted from PIB's official <code>#MinistryName</code> (<code>MinistryNameSubhead</code>) element on each "
        "iframe release page, while language was verified automatically from Unicode script ratios (Devanagari <code>U+0900–U+097F</code> for Hindi; "
        "Gurmukhi <code>U+0A00–U+0A7F</code> for Punjabi). Every record stores its <code>source_url</code> and UTC <code>scraped_at</code> timestamp.",
        styles["Body"]
    ))
    story.append(Paragraph("2.2 Compliance & Data Privacy Statement", styles["H2"]))
    story.append(Paragraph(
        "Before scraping, <code>https://pib.gov.in/robots.txt</code> was checked and returned a soft-404 HTML page with no <code>Disallow</code> rules. "
        "PIB's Copyright Policy (<code>137_2_CopyrightPolicy.aspx</code>) permits free reproduction of published content without prior permission provided "
        "the source is prominently acknowledged and reproduced accurately. Regarding <b>data privacy</b>: only publicly published official Government of India "
        "press releases were collected. No private user data, personal accounts, survey responses, or non-public personally identifiable information (PII) "
        "were gathered; any names appearing in the text belong to public officials cited in official government announcements.",
        styles["Body"]
    ))
    story.append(Paragraph("2.3 Verified Dataset Collection & Split Dates", styles["H2"]))
    story.append(Paragraph(
        "All dataset timestamps were audited directly against <code>hindi_processed.csv</code>, <code>punjabi_processed.csv</code>, and the collection date "
        "(<b>27 December 2026 UTC</b>). Every publication date precedes the scrape timestamp; <i>no future/unreleased data is claimed</i>.",
        styles["Body"]
    ))
    add_table(
        story, "Table 1: Verified Publication Date Ranges and Scrape Timestamps",
        date_audit,
        "All Hindi test records (2026-07-01 to 2026-12-26) and Punjabi records (up to 2026-10-31) were genuinely published prior to collection on 27 December 2026.",
        styles, font_size=7.4
    )
    add_table(
        story, "Table 2: Cleaning, Deduplication & Leakage-Control Summary",
        clean_df,
        "Script validation, exact deduplication, near-duplicate filtering (3-gram Jaccard >= 0.85), and cross-split linked-translation checks removed 17 Hindi and 2 Punjabi records with zero cross-split translation leakage.",
        styles, font_size=7.2
    )

    story.append(Paragraph("3. Exploratory Data Analysis & Preprocessing (Task 2)", styles["H1"]))
    story.append(Paragraph("3.1 Normalization, Masking, Tokenization & Stopword Removal", styles["H2"]))
    story.append(Paragraph(
        "Each release combines the title and first five body sentences. Text is HTML-unescaped, tag-stripped, normalized to <b>Unicode NFC</b>, "
        "and cleaned of URLs, zero-width characters, PIB datelines, and reporter signatures. Explicit ministry names in Hindi, Punjabi, and English are "
        "masked via regex to prevent trivial label leakage; an additional ablation masks prominent cabinet minister names (Section 7.2). "
        "A custom <b>Indic-safe regex tokenizer</b> (<code>[\\u0900-\\u097F\\u0A00-\\u0A7F]+|[A-Za-z]+|\\d+</code>) replaces scikit-learn's default word pattern, "
        "preserving Devanagari and Gurmukhi combining vowel signs (matras), halants, and nuktas. <b>Stopword removal IS performed</b> inside "
        "<code>indic_tokenize(..., remove_stopwords=True, min_len=2)</code> using curated Hindi (<code>HINDI_STOPWORDS</code>) and Punjabi "
        "(<code>PUNJABI_STOPWORDS</code>) sets in <code>text_utils.py</code>, reducing average length from 165.07 words to 102.47 tokens. "
        "By contrast, <code>Char TF-IDF</code> uses <code>analyzer='char_wb'</code> (3–5 grams) directly on cleaned text without word-level stopword removal.",
        styles["Body"]
    ))
    story.append(Paragraph("3.2 Class Balance & Text-Length Statistics", styles["H2"]))
    add_table(
        story, "Table 3: Class Distribution Across Temporal Splits (Hindi) and Zero-Shot Set (Punjabi)",
        dist_df,
        "The eight Hindi ministries are closely balanced (170–183 total releases each; 107–116 train, 28–33 val, 28–37 test). Punjabi (316 total, 22–45 per ministry) is strictly held out for zero-shot cross-lingual evaluation. Balanced class weighting is still applied during training to handle minor residual differences.",
        styles, font_size=7.1
    )
    add_table(
        story, "Table 4: Hindi Corpus Text-Length Statistics (n = 1,405)",
        len_stats,
        "Title-plus-five-sentences truncation produces compact documents with a median of 159.00 words (98.00 non-stopword tokens; 935.00 characters). The wide maximum (877 words) stems from long itemized announcements or dense multi-clause policy sentences before period/danda breaks.",
        styles, font_size=7.4
    )
    add_fig(
        story, FIGS / "02_class_distribution.png", 6.5,
        "Figure 2: Hindi class distribution across temporal splits (Train: 2023–2025, Validation: Jan–Jun 2026, Test: Jul–Dec 2026). All eight ministries maintain balanced representation in every partition.",
        styles
    )
    add_fig(
        story, FIGS / "03_text_lengths.png", 6.5,
        "Figure 3: Hindi word-length histogram (clipped at 400 words; median = 159) and per-ministry boxplots. Lengths are broadly comparable across ministries, reducing length-based shortcut risk.",
        styles
    )

    story.append(Paragraph("4. Feature Extraction & Dimensionality Reduction (Task 3)", styles["H1"]))
    story.append(Paragraph(
        "All vectorizers and selectors were fit strictly on the 897 Hindi training releases. We compared four representations (BoW, Word TF-IDF, Char TF-IDF, "
        "and Word+Char TF-IDF) using balanced Logistic Regression (<code>C=2.0</code>) evaluated on the validation set. On the winning BoW matrix (12,562 features), "
        "we compared no selection against Chi-square, Mutual Information (pre-filtered via Chi-square to 4,000 features for dense MI estimation), and Truncated SVD "
        "(<code>k=200</code> and <code>k=500</code>). <b>Clarification on SVD=300:</b> Table 6 evaluates SVD at <code>k=200</code> and <code>k=500</code> specifically "
        "for the feature-selection benchmark with Logistic Regression; separately, to supply compact standardized dense inputs to the pure-NumPy CPU <code>ScratchDNN</code>, "
        "<code>run_ml_experiments.py</code> fits an independent <code>TruncatedSVD(n_components=300)</code> on the training BoW matrix followed by z-score standardization "
        "(saved in <code>dnn_features.npz</code>).",
        styles["Body"]
    ))
    add_table(
        story, "Table 5: Feature Representation Comparison (Validation Set, Logistic Regression)",
        feat_df,
        "BoW achieved the highest validation Macro F1 (0.9391, accuracy 0.9398), edging out Word TF-IDF (0.9326) and Word+Char TF-IDF (0.9315), although Word+Char TF-IDF achieved the highest validation ROC-AUC (0.9961).",
        styles, font_size=7.3
    )
    add_table(
        story, "Table 6: Feature Selection & Dimensionality Reduction Comparison (Validation Set, BoW)",
        sel_df,
        "Retaining all 12,562 BoW features ('None') achieved the best validation Macro F1 (0.9391). Chi-square (k=10,000) closely followed (0.9358), while Truncated SVD degraded linear accuracy slightly (0.8993 at k=200; 0.9140 at k=500) due to loss of rare discriminative terms.",
        styles, font_size=7.3
    )

    story.append(Paragraph("5. Traditional Machine Learning Models (Task 4)", styles["H1"]))
    story.append(Paragraph(
        "Six traditional classifiers were tuned via <b>5-fold Stratified Cross-Validation</b> optimizing Macro F1 strictly on the training set. "
        "Five models operated on the full 12,562-feature BoW representation; KNN operated on 250-component Truncated SVD features to avoid high-dimensional sparse "
        "distance degradation. Balanced class weighting was enabled wherever supported (Decision Tree, Random Forest, Logistic Regression, LinearSVC). "
        "Naive Bayes used <code>ComplementNB</code>, which is well suited to text classification.",
        styles["Body"]
    ))
    add_table(
        story, "Table 7: Tuned Traditional ML Model Results (Independent Test Set, Jul–Dec 2026)",
        ml_disp,
        "Naive Bayes (ComplementNB) achieved the best validation Macro F1 (0.9438) and best test performance across every metric: Accuracy 0.9459, Macro F1 0.9458, Weighted F1 0.9459, and ROC-AUC 0.9963 in just 0.328 s.",
        styles, font_size=6.5
    )

    story.append(Paragraph("6. Scratch NumPy DNN & Optimization Algorithms (Tasks 5 & 6)", styles["H1"]))
    story.append(Paragraph("6.1 Pure-NumPy Architecture, Forward/Backward Pass & Gradient Check", styles["H2"]))
    story.append(Paragraph(
        "A configurable fully-connected DNN (<code>ScratchDNN</code>) was implemented purely in NumPy inside <code>06_dnn_notebook/03_dnn_from_scratch.ipynb</code> "
        "with no TensorFlow, PyTorch, JAX, or scikit-learn MLPClassifier. It supports arbitrary hidden layers/widths, weight initializations "
        "(<code>Random</code> std=0.05, <code>Xavier</code> sqrt(2/(n<sub>in</sub>+n<sub>out</sub>)), <code>He</code> sqrt(2/n<sub>in</sub>)), hidden activations "
        "(Sigmoid, Tanh, ReLU, Leaky ReLU with alpha=0.01), Softmax output, and Categorical Cross-Entropy loss with optional L1/L2 penalties and class weights.",
        styles["Body"]
    ))
    story.append(Paragraph(
        "<b>Implementation details verified from source:</b> (a) <i>Forward propagation</i> computes <code>Z = A @ W + b</code> at each layer using NumPy matrix "
        "multiplication, applies the configured activation (and optional inverted-dropout mask <code>M = (rand &lt; keep) / keep</code> during training only), and "
        "applies numerically stable Softmax (subtracting row-max) at the output layer. (b) <i>Backward propagation</i> computes exact analytical gradients "
        "<code>dW</code> (including L1 subgradient or L2 penalty term) and <code>db = sum(dZ, axis=0)</code> in reverse layer order. (c) <i>Parameter updates</i> "
        "are executed for <b>both weight matrices (<code>W0..WL</code>) and bias vectors (<code>b0..bL</code>)</b> via <code>optimizer.step(self.params, grads)</code>. "
        "(d) <i>Performance monitoring</i> evaluates full-batch training loss, validation loss, training accuracy, validation accuracy, and validation Macro F1 "
        "(with dropout disabled) at the end of every epoch. Finite-difference gradient checking on a <code>[6, 5, 4, 3]</code> Tanh network with L2 regularization "
        "yielded a maximum relative error of <b>1.611×10<super>-8</super></b> (threshold <code>10<super>-6</super></code>, <b>PASSED</b>).",
        styles["Body"]
    ))
    story.append(Paragraph("6.2 Controlled Six-Optimizer Comparison & Stability Metric", styles["H2"]))
    story.append(Paragraph(
        "All six scratch optimizers in <code>07_optimization_module/optimizers.py</code> were compared using identical network architecture "
        "(<code>[300, 128, 64, 8]</code>, ReLU, He initialization), identical initial weights, identical data splits, class weights, and a 40-epoch budget. "
        "The column <b><code>loss_std_last10</code></b> reports the standard deviation of validation loss over the final 10 epochs "
        "(<code>np.std(val_loss[-10:])</code>), quantifying late-training optimization stability: lower values indicate smoother, more settled convergence.",
        styles["Body"]
    ))
    add_table(
        story, "Table 8: Controlled Optimizer Comparison (Same Initial Weights, Architecture & 40-Epoch Budget)",
        opt_df,
        "RMSProp achieved the highest test Macro F1 (0.8983, ROC-AUC 0.9905), while Adam achieved the lowest final validation loss (0.3843) and second-best stability (loss_std_last10 = 0.0016). Momentum was the most stable (0.0009). Batch GD severely underfit (40 updates total, test Macro F1 0.6002), while SGD incurred 35,880 updates and 20.536 s runtime.",
        styles, font_size=5.9
    )
    add_fig(
        story, FIGS / "04_optimizer_convergence.png", 6.65,
        "Figure 4: Optimizer convergence over 40 epochs (left: training cross-entropy loss; right: validation Macro F1). Adaptive optimizers (Adam, RMSProp) and Momentum converge markedly faster than Mini-Batch GD and Batch GD.",
        styles
    )

    story.append(Paragraph("6.3 Activation Function Comparison", styles["H2"]))
    add_table(
        story, "Table 9: Activation Function Comparison (Validation Set, Adam, lr=0.001, 40 Epochs)",
        act_df,
        "Sigmoid (Xavier initialization) achieved the highest validation Macro F1 (0.9445, accuracy 0.9438) and lowest validation loss (0.2588), outperforming Tanh (0.9329), Leaky ReLU (0.8872), and ReLU (0.8867). In this shallow 2-hidden-layer SVD network, ReLU and Leaky ReLU drove training loss to 0.0014–0.0015 (overfitting aggressively), whereas Sigmoid's gentler gradient dynamics acted as an implicit regularizer (final training loss 0.0215).",
        styles, font_size=7.0
    )
    add_fig(
        story, FIGS / "06_activations.png", 6.65,
        "Figure 5: Activation function comparison (left: validation loss; right: validation Macro F1). Agreeing with Table 9, Sigmoid (Xavier) achieves the strongest validation Macro F1 (0.9445) and lowest validation loss (0.2588), ahead of Tanh (0.9329), Leaky ReLU (0.8872), and ReLU (0.8867).",
        styles
    )

    story.append(Paragraph("7. Hyperparameter Tuning & Regularization (Tasks 7 & 8)", styles["H1"]))
    story.append(Paragraph("7.1 Custom Random Search (30 Trials) & One-Factor Sweeps", styles["H2"]))
    story.append(Paragraph(
        "A custom 30-trial Random Search explored the assignment's suggested hyperparameter space (layers 1–4, neurons 16–128, lr 0.1–0.0001, "
        "batch size 16–128, epochs 50–100, activations, initializations, optimizers, and momentum beta), using early stopping (patience 8) and selecting strictly "
        "on validation Macro F1. Controlled one-factor sweeps isolated each hyperparameter's effect.",
        styles["Body"]
    ))
    add_table(
        story, "Table 10: Top 10 Random Search Trials (Ranked by Validation Macro F1)",
        rs_df.head(10),
        "Trial 17 achieved the best validation Macro F1 (0.9211) using 2 hidden layers of 32 neurons, Sigmoid activation, He initialization, Adam (lr=0.01, batch=64), stopping at epoch 27. Note: In Table 13, 'DNN – Best Configuration' uses Trial 17's architecture/optimizer together with added regularization (l2_lambda=0.01, dropout=0.25, early stopping patience=10), producing a distinct test Macro F1 of 0.8912.",
        styles, font_size=6.2
    )
    add_table(
        story, "Table 11: One-Factor Hyperparameter Sweeps (Validation Set, 35 Epochs)",
        sweep_df,
        "Adam with lr=0.001 yielded the best LR sweep result (0.8867); lr=0.1 diverged (0.0294) and lr=0.0001 underfit (0.7292). Batch size 64 led Macro F1 (0.8905), while batch size 16 gave the lowest val loss (0.3752). Random init (std=0.05) reached 0.9166 val Macro F1 ahead of Xavier (0.8933) and He (0.8867). Deeper networks (3–4 layers) and narrow widths (16 neurons) degraded performance.",
        styles, font_size=6.8
    )
    add_fig(
        story, FIGS / "07_learning_rate.png", 5.8,
        "Figure 6: Learning rate sweep with Adam (validation loss over 35 epochs). lr=0.001 yields the lowest, smoothest loss curve; lr=0.1 fails to converge and lr=0.0001 decreases too slowly.",
        styles
    )
    add_fig(
        story, FIGS / "08_batch_size.png", 5.8,
        "Figure 7: Batch size sweep with Adam (validation Macro F1 over 35 epochs). Mini-batches of 16–64 converge to similar validation Macro F1 (0.8842–0.8905), while batch size 128 lags (0.8589).",
        styles
    )

    story.append(Paragraph("7.2 Regularization, Overfitting & Underfitting Analysis", styles["H2"]))
    add_table(
        story, "Table 12: Regularization Comparison Against Unregularized Overfitting Baseline ([300, 128, 128, 8], Adam)",
        reg_df,
        "Inverted Dropout (0.4) achieved the highest test Macro F1 (0.9142, +0.0422 over the unregularized baseline of 0.8720). Combined (L2+Dropout+ES) achieved the highest validation accuracy (0.9357) and smallest generalization gap (0.0643 vs 0.1004 baseline), stopping at epoch 33.",
        styles, font_size=6.4
    )
    story.append(Paragraph(
        "<b>Why Combined (L2 + Dropout + Early Stopping) scored lower on test than Inverted Dropout alone:</b> "
        "The two experiments used different settings: <i>Inverted Dropout alone</i> used a stronger rate (<code>0.4</code>), no L2 shrinkage, and ran all "
        "<b>60 epochs</b> (val acc 0.9277, test Macro F1 0.9142). <i>Combined</i> used a lighter dropout rate (<code>0.3</code>), added L2 weight decay "
        "(<code>1e-2</code>), and stopped early at <b>epoch 33</b> based on the 249-sample validation set (val acc 0.9357, test Macro F1 0.9019). "
        "The earlier truncation, additional L2 shrinkage bias, and sampling variance on the 259-sample test set explain why Combined outperformed on validation "
        "while trailing Dropout (0.4) alone by 0.0123 Macro F1 on test.",
        styles["Body"]
    ))
    story.append(Paragraph(
        "<b>Explicit Underfitting Analysis:</b> Underfitting is clearly evidenced in four existing experiments: "
        "(1) <i>Batch GD</i> (Table 8, 40 updates) leaves both training loss (0.8817) and validation loss (1.3346) elevated, achieving only 0.6002 test Macro F1; "
        "(2) <i>Adam with lr=0.0001</i> (Table 11) learns too slowly within 35 epochs (val loss 1.1718, Macro F1 0.7292); "
        "(3) <i>Narrow hidden width (16 neurons)</i> (Table 11) creates a capacity bottleneck (val loss 0.6348, Macro F1 0.8232 vs 0.9011 at 128 neurons); and "
        "(4) <i>Deep unregularized stacks (4 layers of 64 neurons)</i> (Table 11) suffer optimization degradation on 897 training samples "
        "(val loss 0.6960, Macro F1 0.8306 vs 0.8985 for 1 hidden layer). Conversely, the unregularized baseline (100% train accuracy, 0.1004 train–val gap) "
        "demonstrates classic overfitting.",
        styles["Body"]
    ))
    add_fig(
        story, FIGS / "05_train_vs_val_loss.png", 6.65,
        "Figure 8: Overfitting analysis — training vs validation loss. Left: unregularized baseline diverges upward after early epochs. Right: Combined (L2 + Dropout + Early Stopping) narrows the gap and halts at epoch 33 near minimum validation loss.",
        styles
    )
    add_fig(
        story, FIGS / "09_regularization.png", 6.5,
        "Figure 9: Regularization comparison of final training accuracy vs independent test accuracy. All four techniques improve unseen test accuracy over the unregularized baseline (0.8726), led by Inverted Dropout 0.4 (0.9151).",
        styles
    )

    story.append(Paragraph("8. Final Evaluation, Extra Experiments & Error Analysis (Task 9)", styles["H1"]))
    story.append(Paragraph("8.1 Final Comparative Leaderboard", styles["H2"]))
    add_table(
        story, "Table 13: Final Comparative Leaderboard (Independent Hindi Test Set, n = 259)",
        lb_df,
        "Naive Bayes (ComplementNB) achieves the highest test Accuracy (0.9459), Macro F1 (0.9458), and ROC-AUC (0.9963) in 0.328 s. 'DNN – Best Configuration' applies Trial 17's architecture/optimizer with added L2 (0.01), dropout (0.25), and early stopping (patience=10), reaching 0.8912 Macro F1 in 0.343 s; pure RMSProp (no extra reg) reached 0.8983 Macro F1, and Inverted Dropout (0.4) reached 0.9142 Macro F1 (Table 12).",
        styles, font_size=6.3
    )
    add_fig(
        story, FIGS / "10_ml_vs_dnn.png", 6.65,
        "Figure 10: Traditional ML vs scratch NumPy DNN performance (Accuracy and Macro F1) on the independent Jul–Dec 2026 Hindi test set. Linear/probabilistic sparse models hold a modest edge over SVD-based NumPy DNNs.",
        styles
    )
    add_fig(
        story, FIGS / "11_training_time.png", 6.3,
        "Figure 11: Training time comparison (seconds) across all evaluated models. ComplementNB (0.328 s) and tuned DNN-Best (0.343 s) are fastest; Random Forest (26.241 s) and KNN GridSearch (13.033 s) take longest.",
        styles
    )
    add_fig(
        story, FIGS / "12_confusion_matrices.png", 6.65,
        "Figure 12: Confusion matrices on the independent test set for the best ML model (ComplementNB, left) and Best Scratch DNN (right). Errors cluster along semantically overlapping ministries (e.g., Agriculture vs Rural Development and Finance vs Education).",
        styles
    )
    add_fig(
        story, FIGS / "13_roc_curves.png", 6.65,
        "Figure 13: One-vs-Rest ROC curves on the independent test set for ComplementNB (left) and Best Scratch DNN (right). Both achieve strong class separability across all eight ministries (macro ROC-AUC 0.9963 and 0.9868 respectively).",
        styles
    )

    story.append(Paragraph("8.2 Extra Experiments & Error Analysis", styles["H2"]))
    add_table(
        story, "Table 14: Extra Experiments — Minister-Name Masking & Zero-Shot Hindi->Punjabi Transfer",
        extra_df,
        "Masking cabinet minister names slightly improved LinearSVC (0.9301 -> 0.9338 Macro F1), indicating that shared ministers (e.g., Agriculture and Rural Development) can act as misleading shortcuts. Deterministic Gurmukhi->Devanagari transliteration raised zero-shot Hindi->Punjabi evaluation (316 unseen Punjabi releases) from 0.0367 to 0.5862 Macro F1 without any Punjabi training data.",
        styles, font_size=7.0
    )
    add_table(
        story, "Table 15: Sample Misclassified Test Releases (Best ML Model: ComplementNB)",
        err_df,
        "Manual inspection shows most errors arise from genuine policy overlap—for example, cross-ministry rural infrastructure, agricultural credit, or Economic Survey chapters covering education/health published by the Ministry of Finance. Full original Hindi titles are preserved in 08_experimental_results/tables/error_analysis_ml.csv (ASCII source URLs shown here to avoid PDF Indic-shaping artifacts).",
        styles, font_size=6.7
    )

    story.append(Paragraph("9. Conclusion, Limitations & Future Scope", styles["H1"]))
    story.append(Paragraph(
        "<b>Conclusion:</b> SahiVibhag demonstrates an end-to-end, leak-free pipeline for classifying Hindi and Punjabi government press releases into eight "
        "ministries using reproducible scripts, executed notebooks, traditional ML models, and a verified pure-NumPy DNN with six scratch optimizers. "
        "With balanced temporal data (1,405 Hindi releases across 2023–2026) and an Indic-safe tokenizer with stopword removal and ministry-name masking, "
        "<b>Naive Bayes (ComplementNB)</b> achieved the best test Macro F1 (<b>0.9458</b>, ROC-AUC <b>0.9963</b>) in 0.328 s, outperforming the best "
        "regularized scratch DNN (<b>0.9142</b> with Inverted Dropout 0.4; <b>0.8983</b> RMSProp baseline). Zero-shot transliteration proved that Unicode "
        "script mapping transfers substantial ministry signal from Hindi to Punjabi (<b>0.5862</b> Macro F1) without labeled Punjabi training data.",
        styles["Body"]
    ))
    story.append(Paragraph("<b>Limitations:</b>", styles["Body"]))
    for b in [
        "Dataset scale is 1,405 Hindi releases (from 5,778 indexed links) due to polite single-threaded scraping throughput (1.5 s delay); scaling to all indexed links would reduce variance further.",
        "Single-source formal government register (PIB) may not generalize directly to informal citizen queries or social media posts.",
        "The pure-NumPy DNN trained on 300-component dense Truncated SVD features rather than full 12,562 sparse dimensions or pretrained multilingual embeddings.",
        "Deterministic Gurmukhi->Devanagari mapping resolves script differences only; Punjabi-specific vocabulary remains untranslated.",
        "The static minister-name list targets prominent 2023–2026 cabinet ministers and may miss minor officials.",
    ]:
        story.append(Paragraph(f"• {b}", styles["Bullet"]))
    story.append(Paragraph("<b>Future Scope:</b> Expand scraping across all 5,778 indexed Hindi links and additional Punjabi releases; evaluate full sparse-input neural layers and fine-tuned Indic transformers (e.g., IndicBERT / MuRIL) as upper-bound benchmarks; add colloquial complaint/FAQ datasets for conversational AI deployment; and explore supervised Punjabi training alongside cross-lingual alignment.", styles["Body"]))

    story.append(Paragraph("10. References & Data Attribution", styles["H1"]))
    for r in [
        "[1] Press Information Bureau (PIB), Government of India. Official Press Releases Portal. https://www.pib.gov.in/",
        "[2] PIB Copyright Policy (137_2_CopyrightPolicy.aspx) and Terms of Use (138_2_TermsofUse.aspx), Government of India. Material reproduced for academic research with source attribution; original URLs and UTC timestamps preserved in 01_raw_dataset/.",
        "[3] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "[4] Harris, C. R. et al. (2020). Array programming with NumPy. Nature, 585, 357–362.",
        "[5] Kingma, D. P. & Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR 2015.",
        "[6] Srivastava, N. et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR, 15, 1929–1958.",
        "[7] Glorot, X. & Bengio, Y. (2010); He, K. et al. (2015). Xavier and He weight initialization formulations.",
    ]:
        story.append(Paragraph(r, styles["Bullet"]))

    # ------------------------------------------------------------------
    # SahiVibhag 2.0 Extension — Phase 1: Explainable AI (XAI)
    # ------------------------------------------------------------------
    import json as _json
    exp_root = Path("experiments")
    e1_path = exp_root / "EXP-XAI-001" / "metrics.json"
    e2_path = exp_root / "EXP-XAI-002" / "metrics.json"
    e3_path = exp_root / "EXP-XAI-003" / "metrics.json"
    e4_path = exp_root / "EXP-XAI-004" / "metrics.json"
    if e1_path.exists() and e2_path.exists() and e3_path.exists() and e4_path.exists():
        e1 = _json.loads(e1_path.read_text(encoding="utf-8"))
        e2 = _json.loads(e2_path.read_text(encoding="utf-8"))
        e3 = _json.loads(e3_path.read_text(encoding="utf-8"))
        e4 = _json.loads(e4_path.read_text(encoding="utf-8"))

        story.append(PageBreak())
        story.append(Paragraph("11. SahiVibhag 2.0 — Explainable AI (Phase 1)", styles["H1"]))
        story.append(Paragraph(
            "This section documents SahiVibhag 2.0 extensions separately from the original UCS551 work above. "
            "Phase 1 introduces deterministic, model-specific Explainable AI (XAI) for the production "
            "<b>BoW + ComplementNB (alpha=1.0)</b> classifier (<i>sahivibhag-cnb-v1.0</i>) via "
            "<b>POST /api/explain</b> and an interactive <b>ExplainabilityPanel</b> in the React frontend.",
            styles["Body"]
        ))
        story.append(Paragraph("11.1 Mathematical Approach (Exact ComplementNB Decomposition)", styles["H2"]))
        story.append(Paragraph(
            "In multi-class mode (K = 8 > 1, norm = False, alpha = 1.0), scikit-learn's ComplementNB computes "
            "<i>w[c, j] = feature_log_prob_[c, j] = -log((sum_{c' != c} N_{c', j} + alpha) / sum_{j'}(sum_{c' != c} N_{c', j'} + alpha))</i> "
            "and scores documents with no class prior: <i>score_c(x) = sum_{j: x_j > 0} x_j * w[c, j]</i>. "
            "Comparing predicted class c* against runner-up r yields exact additive margin contributions "
            "<i>delta_j(c*, r) = x_j * (w[c*, j] - w[r, j])</i> whose sum equals <i>score_{c*}(x) - score_r(x)</i>. "
            "Positive contributions support c*; negative contributions favor r. Softmax-normalized comparative scores "
            "are explicitly labelled <b>uncalibrated</b> and are not claimed as calibrated probabilities.",
            styles["Body"]
        ))
        story.append(Paragraph("11.2 Verified XAI Experiment Results", styles["H2"]))
        xai_df = pd.DataFrame([
            {"Experiment": "EXP-XAI-001", "Focus": "Feature Decomposition", "Key Result": f"HI acc {e1['hindi_accuracy']:.4f}, {e1['hindi_mean_active_features']} active feats ({e1['hindi_mean_unigrams']} uni / {e1['hindi_mean_bigrams']} bi); PA acc {e1['punjabi_accuracy_zero_shot']:.4f} ({e1['punjabi_mean_active_features']} feats)"},
            {"Experiment": "EXP-XAI-002", "Focus": "Reconstruction Faithfulness", "Key Result": f"{e2['exact_match_count']}/{e2['total_explanations_generated']} (100%) exact; max score err {e2['max_score_abs_error']:.1e}; max margin err {e2['max_margin_abs_error']:.3e}"},
            {"Experiment": "EXP-XAI-003", "Focus": "Consistency & Determinism", "Key Result": f"{e3['determinism_exact_matches']}/{e3['determinism_trials']} (100%) deterministic; {e3['linked_hi_pa_pairs_found']} linked HI-PA pairs (agree {e3['linked_pair_agreement_rate']}, Jaccard {e3['linked_pair_mean_topk_jaccard']})"},
            {"Experiment": "EXP-XAI-004", "Focus": "Latency Overhead", "Key Result": f"HI pred {e4['hindi_pred_mean_ms']:.3f} ms vs explain {e4['hindi_explain_mean_ms']:.3f} ms (p95 {e4['hindi_explain_p95_ms']:.3f} ms); overall {e4['overall_explain_mean_ms']:.3f} ms"},
        ])
        add_table(
            story,
            "Table 16: Phase 1 Explainable AI Experiments (n = 259 Hindi Test + 316 Punjabi Zero-Shot)",
            xai_df,
            "All metrics computed directly by experiments/run_xai_experiments.py against the production ComplementNB model without retraining. Backend pytest suite: 17/17 passed; frontend Vite production build passed.",
            styles, font_size=7.0
        )
        add_fig(
            story, exp_root / "EXP-XAI-001" / "active_features_by_ministry.png", 6.2,
            "Figure 14 (EXP-XAI-001): Mean active unigram and bigram features per ministry on the Hindi test set (n=259).",
            styles
        )
        add_fig(
            story, exp_root / "EXP-XAI-002" / "reconstruction_error_hist.png", 5.9,
            "Figure 15 (EXP-XAI-002): Exact ComplementNB reconstruction error distribution across 575 Hindi and Punjabi explanations (all below 1e-7 threshold).",
            styles
        )
        add_fig(
            story, exp_root / "EXP-XAI-004" / "latency_comparison.png", 5.9,
            "Figure 16 (EXP-XAI-004): Prediction vs exact explanation CPU latency (milliseconds) for Hindi and Punjabi inputs.",
            styles
        )

    # ------------------------------------------------------------------
    # SahiVibhag 2.0 Extension — Phase 2: Hinglish & Roman Punjabi
    # ------------------------------------------------------------------
    l1_path = exp_root / "EXP-LANG-001" / "metrics.json"
    l4_path = exp_root / "EXP-LANG-004" / "metrics.json"
    if l1_path.exists() and l4_path.exists():
        l1 = _json.loads(l1_path.read_text(encoding="utf-8"))
        l4 = _json.loads(l4_path.read_text(encoding="utf-8"))
        story.append(PageBreak())
        story.append(Paragraph("12. SahiVibhag 2.0 — Hinglish & Roman Punjabi (Phase 2)", styles["H1"]))
        story.append(Paragraph(
            "Phase 2 extends SahiVibhag to four input scripts — Devanagari Hindi (hi), Gurmukhi Punjabi (pa), "
            "Hinglish (hi-Latn), and Roman Punjabi (pa-Latn) — plus mixed-script inputs, without modifying the "
            "trained ComplementNB model or Phase 1 XAI decomposition. Two normalization strategies are compared: "
            "<b>Approach A</b> (pure phonetic transliteration) and <b>Approach B</b> (language-aware spelling & "
            "domain lexicon normalization with phonetic fallback). New endpoints: <b>POST /api/detect-language</b> "
            "and <b>POST /api/normalize</b>.",
            styles["Body"]
        ))
        lang_df = pd.DataFrame([
            {"Script / Eval Set": r["script"], "n": r["n"], "Accuracy": f"{r['accuracy']:.4f}", "Macro F1": f"{r['macro_f1']:.4f}", "Method": r["method"]}
            for r in l4["summary"]
        ])
        add_table(
            story,
            f"Table 17: Phase 2 Cross-Script Comparison (EXP-LANG-001 Detection Acc: {l1['detection_accuracy']:.4f}, n={l1['n_samples']})",
            lang_df,
            "Note: Roman Hindi and Roman Punjabi subsets are compact, manually verified evaluation sets (n=16 each; mixed HI-EN/PA-EN n=8 each). Approach B's 1.000 score reflects lexicon coverage on those curated terms and must not be interpreted as general open-domain accuracy. Authoritative large-scale benchmarks remain Hindi PIB test (n=259, 0.9458 Macro F1) and Gurmukhi Punjabi zero-shot (n=316, 0.7574 Macro F1).",
            styles, font_size=7.0
        )
        add_fig(
            story, exp_root / "EXP-LANG-001" / "detection_confusion_matrix.png", 4.4,
            "Figure 17 (EXP-LANG-001): 4-script language detection confusion matrix (n=112: 40 hi, 40 pa, 16 hi-Latn, 16 pa-Latn).",
            styles
        )
        add_fig(
            story, exp_root / "EXP-LANG-004" / "cross_script_macro_f1.png", 6.2,
            "Figure 18 (EXP-LANG-004): Cross-script Macro F1 comparison across distinct evaluation sets.",
            styles
        )

    # ------------------------------------------------------------------
    # SahiVibhag 2.0 Extension — Phase 3: Voice-Based Complaint Registration
    # ------------------------------------------------------------------
    v3_path = exp_root / "EXP-VOICE-003" / "metrics.json"
    v4_path = exp_root / "EXP-VOICE-004" / "metrics.json"
    if v3_path.exists() and v4_path.exists():
        v3 = _json.loads(v3_path.read_text(encoding="utf-8"))
        v4 = _json.loads(v4_path.read_text(encoding="utf-8"))
        story.append(Paragraph("13. SahiVibhag 2.0 — Voice Complaint Registration (Phase 3)", styles["H1"]))
        story.append(Paragraph(
            "Phase 3 adds modular browser-native <b>Web Speech API</b> voice input (<i>VoiceComplaintInput</i>) "
            "integrated into LiveClassifier with Type/Speak mode switching, explicit start/stop controls, "
            "live interim preview, read-only original transcript reference, mandatory editable review box "
            "(never auto-submitted), and full privacy disclosure (zero raw audio stored by SahiVibhag). "
            "<b>EXP-VOICE-001/002</b> (live human audio WER/CER) are explicitly marked <b>PENDING</b> "
            "(no human audio corpus available; zero fabricated metrics).",
            styles["Body"]
        ))
        vdf = pd.DataFrame([
            {"Lang": r["language"], "Sim. Drop": f"{r['simulated_token_drop_rate']*100:.0f}%", "n": r["n"], "Acc": f"{r['accuracy']:.4f}", "Macro F1": f"{r['macro_f1']:.4f}", "Fails": r["failures"]}
            for r in v3["results"]
        ])
        add_table(
            story,
            f"Table 18: EXP-VOICE-003 Simulated ASR Token-Drop Robustness (Downstream Latency: {v4['mean_ms']:.2f} ms mean, p95 {v4['p95_ms']:.2f} ms)",
            vdf,
            "Disclosure: Synthetic token-drop perturbation on real PIB text — NOT human audio WER. EXP-VOICE-004 measures post-transcript detect+normalize+predict+explain CPU time only.",
            styles, font_size=7.0
        )
        add_fig(
            story, exp_root / "EXP-VOICE-003" / "asr_noise_robustness.png", 5.8,
            "Figure 19 (EXP-VOICE-003): Simulated transcription token-drop impact on Hindi and Punjabi Macro F1.",
            styles
        )

    # ------------------------------------------------------------------
    # SahiVibhag 2.0 Extension — Phase 4: Complaint Letter Generator
    # ------------------------------------------------------------------
    lt1_path = exp_root / "EXP-LETTER-001" / "metrics.json"
    if lt1_path.exists():
        lt = _json.loads(lt1_path.read_text(encoding="utf-8"))
        story.append(Paragraph("14. SahiVibhag 2.0 — Complaint Letter Generator (Phase 4)", styles["H1"]))
        story.append(Paragraph(
            "Phase 4 integrates a deterministic, template-driven multilingual complaint letter generator "
            "(<b>POST /api/generate-letter</b> and <b>POST /api/generate-letter-pdf</b>) supporting all 8 exact "
            "ministry labels in <b>English (en)</b>, <b>Hindi (hi)</b>, and <b>Punjabi (pa)</b>. "
            "No external LLM API is required, zero personal details or official contact addresses are invented, "
            "and missing fields remain explicit editable placeholders.",
            styles["Body"]
        ))
        lt_df = pd.DataFrame([
            {"Metric": "Total Drafts (8 Ministries x 3 Langs)", "Result": str(lt["total_drafts"])},
            {"Metric": "Required Section Completeness (10/10)", "Result": f"{lt['section_completeness_rate']*100:.1f}%"},
            {"Metric": "Verbatim Complaint Fact Preservation", "Result": f"{lt['fact_preservation_rate']*100:.1f}%"},
            {"Metric": "Fabricated Email / URL Rate", "Result": f"{lt['unsupported_email_or_url_rate']*100:.1f}%"},
            {"Metric": "PDF Export Success Rate (Nirmala.ttc)", "Result": f"{lt['pdf_success_rate']*100:.1f}% (mean {lt['pdf_mean_bytes']:.0f} B)"},
            {"Metric": "Mean Generation / PDF Latency", "Result": f"{lt['mean_gen_latency_ms']:.3f} ms / {lt['pdf_mean_latency_ms']:.2f} ms"},
        ])
        add_table(
            story,
            "Table 19: Phase 4 Complaint Letter Generator Validation (EXP-LETTER-001 to 006)",
            lt_df,
            "Automated factual & structural checks only (human linguistic fluency evaluation not conducted). Full backend pytest suite: 61/61 passed.",
            styles, font_size=7.4
        )

    # ------------------------------------------------------------------
    # SahiVibhag 2.0 Extension — Phase 5: Active Learning & Model Registry
    # ------------------------------------------------------------------
    al1_path = exp_root / "EXP-AL-001" / "metrics.json"
    al2_path = exp_root / "EXP-AL-002" / "metrics.json"
    if al1_path.exists() and al2_path.exists():
        al1 = _json.loads(al1_path.read_text(encoding="utf-8"))
        al2 = _json.loads(al2_path.read_text(encoding="utf-8"))
        story.append(PageBreak())
        story.append(Paragraph("15. SahiVibhag 2.0 — Active Learning &amp; Model Registry (Phase 5)", styles["H1"]))
        story.append(Paragraph(
            "Phase 5 adds a persistent SQLite active learning lifecycle (7 normalized tables + schema versioning), "
            "anonymous feedback collection (<b>POST /api/feedback</b>), uncalibrated uncertainty sampling "
            "(entropy, small margin, least score), fail-closed token-protected admin review &amp; model registry "
            "(<b>/api/admin/*</b>), immutable feedback dataset snapshots, controlled candidate retraining, and "
            "one-click rollback. <b>hindi_test.csv</b> is never included in retraining.",
            styles["Body"]
        ))
        al_df = pd.DataFrame([
            {"Metric": "EXP-AL-001 Error Recall in Top 20% (n=49/249)", "Result": f"{al1['entropy_error_recall_top20']*100:.2f}% (11/14 errors)"},
            {"Metric": "Controlled Simulation Feedback Approved", "Result": f"{al2['simulated_approved']} / {al2['simulated_feedback_submitted']} (hindi_val.csv)"},
            {"Metric": "Baseline Hindi Test Macro F1", "Result": f"{al2['baseline_hindi_test_macro_f1']:.4f}"},
            {"Metric": "Candidate Hindi Test Macro F1", "Result": f"{al2['candidate_hindi_test_macro_f1']:.4f} (+{al2['delta_hindi_macro_f1']:.4f})"},
            {"Metric": "Candidate Punjabi Zero-Shot Macro F1", "Result": f"{al2['candidate_punjabi_macro_f1']:.4f} (vs 0.7574 baseline)"},
            {"Metric": "Candidate Train Time / Size", "Result": f"{al2['train_time_s']:.3f} s / {al2['model_size_bytes']/1e6:.2f} MB"},
            {"Metric": "Promotion & Rollback Verified", "Result": f"{al2['promotion_verified']} / {al2['rollback_verified']}"},
        ])
        add_table(
            story,
            "Table 20: Phase 5 Active Learning & Controlled Retraining Results (EXP-AL-001 to 007)",
            al_df,
            "Disclosure: Retraining results use a controlled simulation from hindi_val.csv — NOT genuine citizen feedback. Notice the slight Punjabi zero-shot shift (-0.0088), confirming the value of multi-language regression gates.",
            styles, font_size=7.2
        )
        add_fig(
            story, exp_root / "EXP-AL-001" / "uncertainty_error_capture.png", 5.6,
            "Figure 20 (EXP-AL-001): Validation error recall achieved by selecting the top 20% most uncertain samples on hindi_val.csv (n=249).",
            styles
        )

    # ------------------------------------------------------------------
    # SahiVibhag 2.0 Extension — Phase 6: Final Integration & Audit
    # ------------------------------------------------------------------
    story.append(Paragraph("16. SahiVibhag 2.0 — Final Integration, Audit &amp; Release Decision (Phase 6)", styles["H1"]))
    story.append(Paragraph(
        "<b>Production Model Decision:</b> The original baseline classifier <b>sahivibhag-cnb-v1.0</b> "
        "(BoW + ComplementNB, alpha=1.0, Hindi test Macro F1 <b>0.9458</b>, ROC-AUC <b>0.9963</b>, "
        "Punjabi zero-shot Macro F1 <b>0.7574</b>) is <b>retained</b> as the production model. "
        "The controlled-simulation candidate (Hindi F1 0.9532, Punjabi zero-shot F1 0.7486, -0.0088 shift) "
        "was <b>NOT promoted</b> due to the multi-language regression gate.",
        styles["Body"]
    ))
    p6_df = pd.DataFrame([
        {"Check": "Backend & E2E Automated Suite (pytest)", "Result": "81 / 81 PASSED (4.10s)"},
        {"Check": "Frontend Production Build (vite build)", "Result": "PASS (606ms, 201.89 kB JS)"},
        {"Check": "Detect / Normalize / Predict / XAI (CPU mean)", "Result": "0.049 / 0.044 / 0.417 / 0.530 ms"},
        {"Check": "Letter Gen / Unicode PDF (CPU mean)", "Result": "0.023 / 45.82 ms (Nirmala.ttc)"},
        {"Check": "Security & Privacy Audit", "Result": "PASS (fail-closed token, 0 hardcoded secrets)"},
        {"Check": "Live Human Audio WER/CER (EXP-VOICE-001/002)", "Result": "PENDING (no human audio corpus)"},
        {"Check": "Deployment Readiness (GitHub Pages vs Flask)", "Result": "Local/Academic Ready; RBAC/HTTPS for prod"},
    ])
    add_table(
        story,
        "Table 21: Phase 6 Final Integration, Performance & Release Verification Summary",
        p6_df,
        "All metrics independently verified against live code and artifacts. Note: ReportLab embeds Nirmala.ttc glyphs with selectable Unicode text without OpenType Indic conjunct reordering; browser Print/Save PDF provides full OS shaping.",
        styles, font_size=7.2
    )

    doc.multiBuild(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"Generated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_pdf()

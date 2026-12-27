const TOPICS = [
  {
    title: "Web Scraping & Ethics",
    text: "Press releases were collected from pib.gov.in using Python requests and BeautifulSoup4 with ASP.NET ViewState postbacks, a polite 1.5 s delay, caching, and resume support. Labels come from PIB's #MinistryName subheading. Only public government releases were collected (no private PII), with source attribution per PIB's Copyright Policy.",
  },
  {
    title: "Preprocessing & Indic Tokenization",
    text: "Each release uses the title plus first 5 sentences. Text is HTML-stripped, normalized to Unicode NFC, cleaned of URLs/datelines/signatures, and masked for explicit ministry names (plus a minister-name masking ablation). A custom Indic-safe regex tokenizer preserves Devanagari/Gurmukhi matras and nuktas, with Hindi and Punjabi stopword removal enabled.",
  },
  {
    title: "BoW, TF-IDF & Feature Selection",
    text: "Compared Bag of Words (BoW), Word TF-IDF, Char TF-IDF, and Word+Char TF-IDF (fit on training data only). BoW achieved the best validation Macro F1 (0.9391). Evaluated no selection against Chi-square, Mutual Information, and Truncated SVD; retaining all 12,562 BoW features performed best for linear models, while 300-component SVD fed the CPU NumPy DNN.",
  },
  {
    title: "Traditional ML Models",
    text: "Six classifiers — KNN (SVD-250), Decision Tree, Random Forest, Complement Naive Bayes, Logistic Regression, and LinearSVC — were tuned with 5-fold Stratified Cross-Validation on the 897 Hindi training releases. Naive Bayes (ComplementNB, alpha=1.0) achieved the best test Macro F1 (94.58%) and ROC-AUC (99.63%).",
  },
  {
    title: "Scratch NumPy DNN",
    text: "Implemented purely in NumPy with configurable hidden layers/widths, Random/Xavier/He initialization, Sigmoid/Tanh/ReLU/Leaky ReLU activations, Softmax output, categorical cross-entropy loss, manual backpropagation, mini-batch shuffling, L1/L2 penalties, inverted dropout, and early stopping. Finite-difference gradient check passed (max relative error 1.611e-08).",
  },
  {
    title: "Optimization Algorithms",
    text: "Six optimizers implemented from scratch in 07_optimization_module/optimizers.py — Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp, and Adam — were compared using identical architecture ([300, 128, 64, 8]), initial weights, data splits, and a 40-epoch budget. RMSProp led test Macro F1 (89.83%); Adam reached the lowest validation loss (0.3843).",
  },
];

export default function About() {
  return (
    <section>
      <div className="page-header">
        <h1>About SahiVibhag</h1>
        <p>
          UCS551: Conversational AI — Accelerated Data Science mini-project pipeline summary,
          using verified implementation details only.
        </p>
      </div>

      <div className="card" style={{ marginBottom: "1rem" }}>
        <h2>Pipeline Overview</h2>
        <img
          src="./figures/01_pipeline_diagram.png"
          alt="SahiVibhag pipeline diagram"
          style={{ width: "100%", borderRadius: "8px", border: "1px solid var(--border)" }}
        />
      </div>

      <div className="grid grid-2">
        {TOPICS.map((item) => (
          <div className="card" key={item.title}>
            <h2>{item.title}</h2>
            <p className="fig-note" style={{ marginTop: 0, fontSize: "0.9rem", color: "var(--muted)" }}>
              {item.text}
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}

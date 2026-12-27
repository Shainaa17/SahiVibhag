import { BEST_MODEL_METRICS, DATASET_STATS, MINISTRIES } from "../data/results.js";

export default function Overview({ onNavigate }) {
  return (
    <section>
      <div className="page-header">
        <h1>SahiVibhag Dashboard</h1>
        <p>
          Automated classification of short Hindi and Punjabi Government of India press releases
          into eight ministries, comparing traditional machine learning models with a pure-NumPy
          Deep Neural Network implemented from scratch.
        </p>
      </div>

      <div className="grid grid-4" style={{ marginBottom: "1rem" }}>
        <div className="card">
          <div className="kpi-label">Hindi Dataset</div>
          <div className="kpi-value">{DATASET_STATS.hindiTotal.toLocaleString()}</div>
          <div className="kpi-sub">Clean PIB releases (2023–2026)</div>
        </div>
        <div className="card">
          <div className="kpi-label">Punjabi Dataset</div>
          <div className="kpi-value">{DATASET_STATS.punjabiTotal}</div>
          <div className="kpi-sub">Zero-shot cross-lingual evaluation</div>
        </div>
        <div className="card">
          <div className="kpi-label">Ministries</div>
          <div className="kpi-value">{MINISTRIES.length}</div>
          <div className="kpi-sub">Balanced classification labels</div>
        </div>
        <div className="card">
          <div className="kpi-label">Best Macro F1</div>
          <div className="kpi-value accent">{BEST_MODEL_METRICS.macroF1.toFixed(2)}%</div>
          <div className="kpi-sub">ComplementNB (test set)</div>
        </div>
      </div>

      <div className="grid grid-2" style={{ marginBottom: "1rem" }}>
        <div className="card">
          <h2>Temporal Split (Hindi)</h2>
          <div className="split-row">
            <span>Training ({DATASET_STATS.trainWindow})</span>
            <strong>{DATASET_STATS.hindiTrain} releases</strong>
          </div>
          <div className="split-row">
            <span>Validation ({DATASET_STATS.valWindow})</span>
            <strong>{DATASET_STATS.hindiVal} releases</strong>
          </div>
          <div className="split-row">
            <span>Independent Test ({DATASET_STATS.testWindow})</span>
            <strong>{DATASET_STATS.hindiTest} releases</strong>
          </div>
          <p className="fig-note">
            All vectorizers, selectors, and scalers are fitted on the Hindi training split only.
            Punjabi releases are strictly held out for zero-shot evaluation.
          </p>
        </div>

        <div className="card">
          <h2>Quick Navigation</h2>
          <p className="fig-note" style={{ marginTop: 0, marginBottom: "0.9rem" }}>
            Explore live inference through the local Flask API, compare ML vs scratch NumPy DNN
            metrics, or inspect the original 300-dpi experiment plots.
          </p>
          <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
            <button className="btn-primary" type="button" onClick={() => onNavigate("classify")}>
              Try Live Classification
            </button>
            <button className="btn-ghost" type="button" onClick={() => onNavigate("performance")}>
              View Model Performance
            </button>
            <button className="btn-ghost" type="button" onClick={() => onNavigate("experiments")}>
              Browse Experiments
            </button>
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Eight Target Ministries</h2>
        <div className="pill-grid">
          {MINISTRIES.map((m) => (
            <div className="ministry-pill" key={m.name}>
              <div className="ministry-name">{m.name}</div>
              <div className="ministry-counts">
                Hindi: {m.hiTotal} &middot; Punjabi: {m.paTotal}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

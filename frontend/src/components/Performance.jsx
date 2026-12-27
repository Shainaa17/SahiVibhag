import { BEST_MODEL_METRICS, EXTRA_HIGHLIGHTS, LEADERBOARD } from "../data/results.js";

export default function Performance() {
  return (
    <section>
      <div className="page-header">
        <h1>Model Performance</h1>
        <p>
          Verified independent test set results (Jul–Dec 2026, n = 259 Hindi releases) from{" "}
          <code>final_leaderboard.csv</code> and <code>extra_experiments.csv</code>.
        </p>
      </div>

      <div className="grid grid-4" style={{ marginBottom: "1rem" }}>
        <div className="card">
          <div className="kpi-label">Naive Bayes Accuracy</div>
          <div className="kpi-value accent">{BEST_MODEL_METRICS.accuracy.toFixed(2)}%</div>
          <div className="kpi-sub">ComplementNB (alpha=1.0)</div>
        </div>
        <div className="card">
          <div className="kpi-label">Macro F1</div>
          <div className="kpi-value accent">{BEST_MODEL_METRICS.macroF1.toFixed(2)}%</div>
          <div className="kpi-sub">Balanced across 8 classes</div>
        </div>
        <div className="card">
          <div className="kpi-label">Weighted F1</div>
          <div className="kpi-value">{BEST_MODEL_METRICS.weightedF1.toFixed(2)}%</div>
          <div className="kpi-sub">Support-weighted average</div>
        </div>
        <div className="card">
          <div className="kpi-label">ROC-AUC (OvR)</div>
          <div className="kpi-value">{BEST_MODEL_METRICS.rocAuc.toFixed(2)}%</div>
          <div className="kpi-sub">Macro one-vs-rest AUC</div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: "1rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.8rem" }}>
          <h2 style={{ marginBottom: 0 }}>ML vs Scratch NumPy DNN (Test Macro F1)</h2>
          <div style={{ display: "flex", gap: "0.5rem" }}>
            <span className="badge badge-ml">Traditional ML</span>
            <span className="badge badge-dnn">Scratch NumPy DNN</span>
          </div>
        </div>
        {LEADERBOARD.map((row) => (
          <div className="bar-row" key={row.model}>
            <div className="bar-label" title={row.model}>{row.model}</div>
            <div className="bar-track">
              <div
                className={`bar-fill ${row.type === "ML" ? "ml" : "dnn"}`}
                style={{ width: `${row.macroF1 * 100}%` }}
              />
            </div>
            <div className="bar-val">{(row.macroF1 * 100).toFixed(2)}%</div>
          </div>
        ))}
        <p className="fig-note">
          Separately, adding Inverted Dropout (0.4) to the 2-layer ReLU DNN lifted its test Macro F1 to{" "}
          <strong>91.42%</strong> (table in Experiments).
        </p>
      </div>

      <div className="grid grid-2">
        <div className="card table-scroll">
          <h2>Full Leaderboard</h2>
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">Accuracy</th>
                <th className="num">Macro F1</th>
                <th className="num">ROC-AUC</th>
                <th className="num">Train (s)</th>
              </tr>
            </thead>
            <tbody>
              {LEADERBOARD.map((r) => (
                <tr key={r.model}>
                  <td>{r.model}</td>
                  <td className="num">{(r.accuracy * 100).toFixed(2)}%</td>
                  <td className="num"><strong>{(r.macroF1 * 100).toFixed(2)}%</strong></td>
                  <td className="num">{(r.rocAuc * 100).toFixed(2)}%</td>
                  <td className="num">{r.trainTime.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card">
          <h2>Original Comparison Figure &amp; Ablations</h2>
          <img
            src="./figures/10_ml_vs_dnn.png"
            alt="Traditional ML vs Scratch NumPy DNN"
            style={{ width: "100%", borderRadius: "8px", border: "1px solid var(--border)", marginBottom: "0.9rem" }}
          />
          {EXTRA_HIGHLIGHTS.map((item) => (
            <div className="split-row" key={item.label} style={{ fontSize: "0.84rem" }}>
              <span>{item.label}</span>
              <strong>{item.value}</strong>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

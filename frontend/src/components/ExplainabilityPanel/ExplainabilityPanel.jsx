import { useState } from "react";

function ContributionList({ items, emptyText, tone }) {
  if (!items || items.length === 0) {
    return <p className="fig-note" style={{ marginTop: 0 }}>{emptyText}</p>;
  }
  const maxAbs = Math.max(...items.map((i) => Math.abs(i.margin_contribution)), 1e-6);

  return (
    <div className="xai-list">
      {items.map((item) => {
        const val = item.margin_contribution;
        const pct = Math.max((Math.abs(val) / maxAbs) * 100, 4);
        return (
          <div className="xai-item" key={`${item.feature}-${item.feature_index}`}>
            <div className="xai-term-row">
              <span className="xai-term" title={`Count: ${item.count}, ${item.ngram_type}`}>
                {item.feature}
              </span>
              <span className={`xai-tag ${item.ngram_type === "bigram" ? "bigram" : "unigram"}`}>
                {item.ngram_type}
              </span>
            </div>
            <div className="xai-bar-track">
              <div
                className={`xai-bar-fill ${tone}`}
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className={`xai-val ${tone}`}>
              {val >= 0 ? "+" : ""}
              {val.toFixed(3)}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export default function ExplainabilityPanel({ explanation }) {
  const [showTechnical, setShowTechnical] = useState(false);
  const [featureView, setFeatureView] = useState("all");

  if (!explanation) return null;

  const {
    predicted_ministry: predicted,
    runner_up_ministry: runnerUp,
    scores,
    supporting_features: supporting,
    opposing_features: opposing,
    top_words: topWords,
    top_phrases: topPhrases,
    alternative_predictions: alternatives,
    human_readable_explanation: summary,
    faithfulness,
    technical_explanation: tech,
    model_version: modelVersion,
  } = explanation;

  const maxScore = Math.max(...alternatives.map((a) => a.normalized_comparative_score), 1e-6);

  return (
    <div className="xai-panel">
      <div className="xai-header">
        <div>
          <div className="kpi-label">Explainable AI &middot; Exact ComplementNB Decomposition</div>
          <h3 className="xai-title">
            Why <span className="accent">{predicted}</span> over {runnerUp}?
          </h3>
        </div>
        <div className="xai-badges">
          <span className="badge badge-warn" title={scores.note}>
            Uncalibrated Score
          </span>
          <span className={`badge ${faithfulness.is_exact ? "badge-ok" : "badge-warn"}`}>
            {faithfulness.is_exact ? "Exact Match Verified" : "Check Error"}
          </span>
        </div>
      </div>

      {/* Natural-language summary */}
      <div className="xai-summary">{summary}</div>

      {/* Score breakdown KPIs */}
      <div className="grid grid-3" style={{ marginTop: "0.9rem", marginBottom: "1rem" }}>
        <div className="xai-kpi">
          <div className="kpi-label">Raw Decision Score</div>
          <div className="xai-kpi-val">{scores.decision_score.toFixed(3)}</div>
          <div className="kpi-sub">Sum of x<sub>j</sub> &middot; w<sub>c*,j</sub></div>
        </div>
        <div className="xai-kpi">
          <div className="kpi-label">Margin vs Runner-Up</div>
          <div className="xai-kpi-val accent">+{scores.score_margin.toFixed(3)}</div>
          <div className="kpi-sub">{predicted} vs {runnerUp}</div>
        </div>
        <div className="xai-kpi">
          <div className="kpi-label">Normalized Comparative Score</div>
          <div className="xai-kpi-val">{(scores.normalized_comparative_score * 100).toFixed(2)}%</div>
          <div className="kpi-sub">Softmax (uncalibrated, not probability)</div>
        </div>
      </div>

      {/* Feature view toggle */}
      <div className="xai-toolbar">
        <div className="kpi-label" style={{ marginBottom: 0 }}>Feature Contributions</div>
        <div className="segmented" role="group" aria-label="Feature type filter">
          <button
            type="button"
            className={featureView === "all" ? "active" : ""}
            onClick={() => setFeatureView("all")}
          >
            Support / Oppose
          </button>
          <button
            type="button"
            className={featureView === "words" ? "active" : ""}
            onClick={() => setFeatureView("words")}
          >
            Top Words ({topWords.length})
          </button>
          <button
            type="button"
            className={featureView === "phrases" ? "active" : ""}
            onClick={() => setFeatureView("phrases")}
          >
            Top Phrases ({topPhrases.length})
          </button>
        </div>
      </div>

      {featureView === "all" && (
        <div className="grid grid-2" style={{ marginTop: "0.75rem" }}>
          <div className="xai-subcard">
            <h4>Supporting {predicted} (+)</h4>
            <ContributionList
              items={supporting}
              tone="pos"
              emptyText="No active vocabulary features positively separated the predicted ministry from the runner-up."
            />
          </div>
          <div className="xai-subcard">
            <h4>Opposing / Favoring {runnerUp} (&minus;)</h4>
            <ContributionList
              items={opposing}
              tone="neg"
              emptyText="No active vocabulary features favored the runner-up ministry."
            />
          </div>
        </div>
      )}

      {featureView === "words" && (
        <div className="xai-subcard" style={{ marginTop: "0.75rem" }}>
          <h4>Top Unigram Contributions (margin vs {runnerUp})</h4>
          <ContributionList
            items={topWords}
            tone="pos"
            emptyText="No matching unigram features found in the vocabulary."
          />
        </div>
      )}

      {featureView === "phrases" && (
        <div className="xai-subcard" style={{ marginTop: "0.75rem" }}>
          <h4>Top Bigram Phrase Contributions (margin vs {runnerUp})</h4>
          <ContributionList
            items={topPhrases}
            tone="pos"
            emptyText="No matching bigram phrases found in the vocabulary."
          />
        </div>
      )}

      {/* Alternative predictions */}
      <div className="xai-subcard" style={{ marginTop: "0.9rem" }}>
        <h4>Alternative Ministry Scores (All 8 Classes)</h4>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Ministry</th>
                <th className="num">Decision Score</th>
                <th className="num">Margin vs Top</th>
                <th style={{ width: "160px" }}>Comparative Score*</th>
              </tr>
            </thead>
            <tbody>
              {alternatives.map((alt) => (
                <tr key={alt.ministry} className={alt.rank === 1 ? "xai-top-row" : ""}>
                  <td>{alt.rank}</td>
                  <td><strong>{alt.ministry}</strong></td>
                  <td className="num">{alt.decision_score.toFixed(4)}</td>
                  <td className="num">{alt.margin_vs_top === 0 ? "0.0000" : alt.margin_vs_top.toFixed(4)}</td>
                  <td>
                    <div className="xai-alt-score">
                      <div className="bar-track" style={{ height: "8px", flex: 1 }}>
                        <div
                          className="bar-fill ml"
                          style={{ width: `${Math.max((alt.normalized_comparative_score / maxScore) * 100, 1)}%` }}
                        />
                      </div>
                      <span>{(alt.normalized_comparative_score * 100).toFixed(1)}%</span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="fig-note">
          *Softmax-normalized comparative score derived from raw ComplementNB decision scores. Not a calibrated probability.
        </p>
      </div>

      {/* Expandable technical explanation */}
      <div className="xai-tech-toggle">
        <button
          type="button"
          className="btn-ghost"
          onClick={() => setShowTechnical((v) => !v)}
          aria-expanded={showTechnical}
        >
          {showTechnical ? "Hide Technical Details" : "Show Technical Details & Verification"}
        </button>
      </div>

      {showTechnical && (
        <div className="xai-tech-box">
          <div className="split-row">
            <span>Model Version</span>
            <code>{modelVersion}</code>
          </div>
          <div className="split-row">
            <span>Classifier</span>
            <code>{tech.classifier}</code>
          </div>
          <div className="split-row">
            <span>Decision Formula</span>
            <code>{tech.decision_formula}</code>
          </div>
          <div className="split-row">
            <span>Margin Formula</span>
            <code>{tech.margin_formula}</code>
          </div>
          <div className="split-row">
            <span>Active Unigrams / Bigrams</span>
            <strong>{tech.total_active_unigrams} / {tech.total_active_bigrams}</strong>
          </div>
          <div className="split-row">
            <span>Score Reconstruction Error</span>
            <code>{faithfulness.score_abs_error.toExponential(3)}</code>
          </div>
          <div className="split-row">
            <span>Margin Reconstruction Error</span>
            <code>{faithfulness.margin_abs_error.toExponential(3)}</code>
          </div>
        </div>
      )}
    </div>
  );
}

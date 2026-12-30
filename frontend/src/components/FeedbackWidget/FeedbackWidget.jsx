import { useState } from "react";
import { submitFeedback } from "../../services/feedbackService.js";

const MINISTRIES = [
  "Agriculture",
  "Education",
  "Finance",
  "Health",
  "Labour",
  "Railways",
  "Road Transport",
  "Rural Development",
];

export default function FeedbackWidget({ result }) {
  const [choice, setChoice] = useState(null); // "yes" | "no"
  const [corrected, setCorrected] = useState("");
  const [note, setNote] = useState("");
  const [loading, setLoading] = useState(false);
  const [saved, setSaved] = useState(null);
  const [error, setError] = useState("");

  if (!result) return null;

  async function handleSubmit(isCorrect) {
    setError("");
    if (!isCorrect && !corrected) {
      setError("Please select the correct ministry before submitting.");
      return;
    }
    setLoading(true);
    try {
      const data = await submitFeedback({
        original_text: result.original_text,
        normalized_text: result.normalized_text,
        input_language: result.effective_language || result.detected_language,
        predicted_ministry: result.predicted_ministry,
        is_correct: isCorrect,
        user_corrected_ministry: isCorrect ? null : corrected,
        probabilities: result.probabilities,
        decision_score: result.decision_score,
        model_version: result.model_version,
        user_note: note || null,
      });
      setSaved(data);
    } catch (err) {
      setError(err.message || "Could not submit feedback.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="letter-panel" style={{ marginTop: "1rem" }}>
      <div className="kpi-label">Active Learning Feedback (Anonymous &middot; No Personal Data Stored)</div>
      <h3 className="xai-title" style={{ marginBottom: "0.4rem" }}>
        Was <strong>{result.predicted_ministry}</strong> the right ministry?
      </h3>

      {saved ? (
        <div className="badge badge-ok" style={{ marginTop: "0.4rem", padding: "0.45rem 0.75rem" }}>
          Feedback recorded ({saved.id}) — queued for human review before any model update.
        </div>
      ) : (
        <>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginTop: "0.5rem" }}>
            <button
              type="button"
              className={`lang-pill ${choice === "yes" ? "active" : ""}`}
              disabled={loading}
              onClick={() => {
                setChoice("yes");
                handleSubmit(true);
              }}
            >
              Yes, Correct
            </button>
            <button
              type="button"
              className={`lang-pill ${choice === "no" ? "active" : ""}`}
              disabled={loading}
              onClick={() => setChoice("no")}
            >
              No, Incorrect
            </button>
          </div>

          {choice === "no" && (
            <div style={{ marginTop: "0.75rem", display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "center" }}>
              <select
                className="text-input"
                style={{ maxWidth: "240px" }}
                value={corrected}
                onChange={(e) => setCorrected(e.target.value)}
                aria-label="Select correct ministry"
              >
                <option value="">Select correct ministry...</option>
                {MINISTRIES.filter((m) => m !== result.predicted_ministry).map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
              <input
                className="text-input"
                style={{ maxWidth: "300px" }}
                placeholder="Optional note (no personal info)"
                value={note}
                onChange={(e) => setNote(e.target.value)}
              />
              <button
                type="button"
                className="btn-primary"
                disabled={loading}
                onClick={() => handleSubmit(false)}
              >
                {loading ? "Saving..." : "Submit Correction"}
              </button>
            </div>
          )}

          {error && <div className="error-box" style={{ marginTop: "0.65rem" }}>{error}</div>}
          <p className="fig-note" style={{ marginTop: "0.5rem" }}>
            Unverified feedback is stored separately from the original PIB dataset and never automatically retrains the model.
          </p>
        </>
      )}
    </div>
  );
}

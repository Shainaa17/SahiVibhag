import { useState } from "react";
import {
  createDatasetVersion,
  fetchAdminAnalytics,
  fetchModels,
  fetchReviewQueue,
  fetchUncertaintyQueue,
  postReviewAction,
  promoteModelVersion,
  rollbackProductionModel,
  trainCandidateModel,
} from "../../services/feedbackService.js";

export default function AdminDashboard() {
  const [token, setToken] = useState("");
  const [connected, setConnected] = useState(false);
  const [analytics, setAnalytics] = useState(null);
  const [queue, setQueue] = useState([]);
  const [uncertain, setUncertain] = useState([]);
  const [strategy, setStrategy] = useState("entropy");
  const [models, setModels] = useState([]);
  const [lastDataset, setLastDataset] = useState(null);
  const [statusMsg, setStatusMsg] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function loadAll(tok = token, strat = strategy) {
    setError("");
    setLoading(true);
    try {
      const [a, q, u, m] = await Promise.all([
        fetchAdminAnalytics(tok),
        fetchReviewQueue(tok),
        fetchUncertaintyQueue(tok, strat),
        fetchModels(tok),
      ]);
      setAnalytics(a);
      setQueue(q.items || []);
      setUncertain(u.items || []);
      setModels(m.models || []);
      setConnected(true);
    } catch (err) {
      setError(err.message || "Admin authentication or load failed.");
      setConnected(false);
    } finally {
      setLoading(false);
    }
  }

  async function handleReview(fid, action, finalLabel) {
    setError("");
    setStatusMsg("");
    try {
      await postReviewAction(token, {
        feedback_id: fid,
        action,
        final_label: finalLabel,
        reviewer_id: "dashboard-reviewer",
      });
      setStatusMsg(`Review recorded: ${action} (${fid})`);
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleCreateDatasetAndTrain() {
    setError("");
    setStatusMsg("");
    setLoading(true);
    try {
      const ds = await createDatasetVersion(token, "Approved feedback snapshot from AdminDashboard");
      setLastDataset(ds);
      const trained = await trainCandidateModel(token, ds.version, 1.0);
      setStatusMsg(
        `Trained candidate ${trained.model_version} (HI Macro F1: ${trained.metrics.hindi_test.macro_f1.toFixed(4)}, rec: ${trained.metrics.promotion_recommendation})`
      );
      await loadAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handlePromote(version) {
    setError("");
    setStatusMsg("");
    try {
      await promoteModelVersion(token, version, "Approved via AdminDashboard");
      setStatusMsg(`Promoted model ${version} to production.`);
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleRollback() {
    setError("");
    setStatusMsg("");
    try {
      const res = await rollbackProductionModel(token, "Manual rollback via AdminDashboard");
      setStatusMsg(`Rolled back from ${res.from_version} to ${res.to_version}.`);
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <section>
      <div className="page-header">
        <h1>Admin &amp; Active Learning Dashboard</h1>
        <p>
          Human-in-the-loop review queue, uncertainty sampling, dataset versioning, controlled candidate retraining,
          and model registry. All figures come strictly from persisted SQLite records (no mock statistics).
        </p>
      </div>

      <div className="card" style={{ marginBottom: "1rem" }}>
        <div style={{ display: "flex", gap: "0.65rem", alignItems: "center", flexWrap: "wrap" }}>
          <input
            type="password"
            className="text-input"
            style={{ maxWidth: "320px" }}
            placeholder="Enter SAHIVIBHAG_ADMIN_TOKEN"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            aria-label="Admin API token"
          />
          <button type="button" className="btn-primary" disabled={loading || !token} onClick={() => loadAll()}>
            {loading ? "Loading..." : connected ? "Refresh Dashboard" : "Connect Admin API"}
          </button>
          <span className="fig-note" style={{ marginTop: 0 }}>
            No credentials are hardcoded. Set <code>SAHIVIBHAG_ADMIN_TOKEN</code> in the backend environment.
          </span>
        </div>
        {error && <div className="error-box">{error}</div>}
        {statusMsg && <div className="badge badge-ok" style={{ marginTop: "0.7rem", padding: "0.45rem 0.75rem" }}>{statusMsg}</div>}
      </div>

      {connected && analytics && (
        <>
          <div className="grid grid-4" style={{ marginBottom: "1rem" }}>
            <div className="card">
              <div className="kpi-label">Total Feedback</div>
              <div className="kpi-value">{analytics.total_feedback}</div>
              <div className="kpi-sub">Correct: {analytics.correct_predictions} &middot; Incorrect: {analytics.incorrect_predictions}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Pending Review</div>
              <div className="kpi-value accent">{analytics.pending_review}</div>
              <div className="kpi-sub">Awaiting human verification</div>
            </div>
            <div className="card">
              <div className="kpi-label">Approved Samples</div>
              <div className="kpi-value">{analytics.approved}</div>
              <div className="kpi-sub">Eligible for candidate retraining</div>
            </div>
            <div className="card">
              <div className="kpi-label">Rejected</div>
              <div className="kpi-value">{analytics.rejected}</div>
              <div className="kpi-sub">Excluded from training</div>
            </div>
          </div>

          <div className="card" style={{ marginBottom: "1rem" }}>
            <h2>Human Review Queue ({queue.length})</h2>
            {queue.length === 0 ? (
              <p className="fig-note" style={{ marginTop: 0 }}>No pending feedback items.</p>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Complaint</th>
                      <th>Lang</th>
                      <th>Predicted</th>
                      <th>User Correction</th>
                      <th>Entropy</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {queue.map((item) => (
                      <tr key={item.id}>
                        <td style={{ maxWidth: "280px" }}>{item.original_text}</td>
                        <td>{item.input_language}</td>
                        <td>{item.predicted_ministry}</td>
                        <td>{item.user_corrected_ministry || "—"}</td>
                        <td className="num">{item.predictive_entropy != null ? Number(item.predictive_entropy).toFixed(3) : "—"}</td>
                        <td style={{ whiteSpace: "nowrap" }}>
                          <button type="button" className="btn-ghost" onClick={() => handleReview(item.id, "approve", item.user_corrected_ministry || item.predicted_ministry)}>
                            Approve
                          </button>{" "}
                          <button type="button" className="btn-ghost" onClick={() => handleReview(item.id, "reject", null)}>
                            Reject
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="grid grid-2" style={{ marginBottom: "1rem" }}>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.6rem" }}>
                <h2 style={{ marginBottom: 0 }}>Uncertainty Queue</h2>
                <select
                  className="text-input"
                  style={{ maxWidth: "160px" }}
                  value={strategy}
                  onChange={(e) => {
                    const s = e.target.value;
                    setStrategy(s);
                    loadAll(token, s);
                  }}
                >
                  <option value="entropy">High Entropy</option>
                  <option value="margin">Small Margin</option>
                  <option value="least_confidence">Least Score</option>
                </select>
              </div>
              {uncertain.length === 0 ? (
                <p className="fig-note" style={{ marginTop: 0 }}>No pending uncertain samples.</p>
              ) : (
                uncertain.slice(0, 5).map((u) => (
                  <div className="split-row" key={u.id}>
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: "240px" }}>
                      {u.original_text}
                    </span>
                    <strong>{u.predicted_ministry}</strong>
                  </div>
                ))
              )}
            </div>

            <div className="card">
              <h2>Controlled Retraining &amp; Promotion</h2>
              <p className="fig-note" style={{ marginTop: 0 }}>
                Exports approved feedback into an immutable dataset version, trains a candidate ComplementNB
                alongside <code>hindi_train.csv</code> (never <code>hindi_test.csv</code>), and evaluates on the fixed benchmark.
              </p>
              <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", marginTop: "0.75rem" }}>
                <button type="button" className="btn-primary" disabled={loading} onClick={handleCreateDatasetAndTrain}>
                  Create Dataset &amp; Train Candidate
                </button>
                <button type="button" className="btn-ghost" disabled={loading} onClick={handleRollback}>
                  Rollback Production
                </button>
              </div>
              {lastDataset && (
                <p className="fig-note">
                  Last dataset snapshot: <code>{lastDataset.version}</code> ({lastDataset.approved_feedback_count} approved rows)
                </p>
              )}
            </div>
          </div>

          <div className="card">
            <h2>Model Registry ({models.length})</h2>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Version</th>
                    <th>Dataset</th>
                    <th>Status</th>
                    <th className="num">HI Test F1</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m.id}>
                      <td><code>{m.version}</code></td>
                      <td><code>{m.dataset_version}</code></td>
                      <td><span className={`badge ${m.status === "production" ? "badge-ok" : "badge-indigo"}`}>{m.status}</span></td>
                      <td className="num">
                        {m.metrics?.hindi_test?.macro_f1 != null
                          ? m.metrics.hindi_test.macro_f1.toFixed(4)
                          : m.metrics?.hindi_test_macro_f1 != null
                            ? m.metrics.hindi_test_macro_f1.toFixed(4)
                            : "—"}
                      </td>
                      <td>
                        {m.status !== "production" && (
                          <button type="button" className="btn-ghost" onClick={() => handlePromote(m.version)}>
                            Promote
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </section>
  );
}

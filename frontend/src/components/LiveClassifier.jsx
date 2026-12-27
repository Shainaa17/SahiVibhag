import { useEffect, useState } from "react";

const SAMPLES = {
  hi: "खरीफ फसलों की बुवाई और सिंचाई सहायता बढ़ाने के लिए किसानों को न्यूनतम समर्थन मूल्य तथा उर्वरक सब्सिडी का सीधा लाभ दिया जाएगा।",
  pa: "ਕਿਸਾਨਾਂ ਦੀ ਆਮਦਨ ਵਧਾਉਣ ਲਈ ਫ਼ਸਲਾਂ ਦੀ ਖ਼ਰੀਦ ਅਤੇ ਬੀਜ ਸਬਸਿਡੀ ਦੀ ਨਵੀਂ ਯੋਜਨਾ ਲਾਗੂ ਕੀਤੀ ਜਾਵੇਗੀ।",
};

export default function LiveClassifier() {
  const [language, setLanguage] = useState("hi");
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [backend, setBackend] = useState({ state: "checking", model: "" });

  useEffect(() => {
    let active = true;
    fetch("/api/health")
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("offline"))))
      .then((data) => {
        if (active) setBackend({ state: "online", model: data.model, nTrain: data.train_samples });
      })
      .catch(() => {
        if (active) setBackend({ state: "offline", model: "" });
      });
    return () => {
      active = false;
    };
  }, []);

  async function handleClassify(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    if (text.trim().length < 10) {
      setError("Please enter at least 10 characters of Hindi or Punjabi text.");
      return;
    }
    setLoading(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, language }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || "Classification request failed.");
      } else {
        setResult(data);
      }
    } catch {
      setError(
        "Flask backend is not running at http://127.0.0.1:5000. Start frontend/backend/app.py to get real model predictions (no fake predictions are shown)."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <section>
      <div className="page-header">
        <h1>Live Classification</h1>
        <p>
          Classify Hindi or Punjabi text using the exact winning <strong>BoW + ComplementNB (alpha=1.0)</strong> pipeline
          served via the local Flask API. Punjabi input is transliterated from Gurmukhi to Devanagari before zero-shot inference.
        </p>
      </div>

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", marginBottom: "1rem" }}>
          <h2 style={{ marginBottom: 0 }}>Enter Release Text</h2>
          {backend.state === "online" && (
            <span className="badge badge-ok">API Connected &middot; {backend.model}</span>
          )}
          {backend.state === "offline" && (
            <span className="badge badge-warn">Backend offline &middot; Start Flask API</span>
          )}
          {backend.state === "checking" && (
            <span className="badge badge-indigo">Checking Flask API...</span>
          )}
        </div>

        <form onSubmit={handleClassify}>
          <label className="form-label" htmlFor="classify-text">
            Hindi or Punjabi press-release excerpt
          </label>
          <textarea
            id="classify-text"
            className="textarea"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder={
              language === "hi"
                ? "यहाँ हिंदी पाठ दर्ज करें..."
                : "ਇੱਥੇ ਪੰਜਾਬੀ ਪਾਠ ਦਰਜ ਕਰੋ..."
            }
          />

          <div className="controls-row">
            <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
              <div className="segmented" role="group" aria-label="Language selector">
                <button
                  type="button"
                  className={language === "hi" ? "active" : ""}
                  onClick={() => setLanguage("hi")}
                >
                  Hindi (Devanagari)
                </button>
                <button
                  type="button"
                  className={language === "pa" ? "active" : ""}
                  onClick={() => setLanguage("pa")}
                >
                  Punjabi (Gurmukhi)
                </button>
              </div>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => {
                  setText(SAMPLES[language]);
                  setError("");
                  setResult(null);
                }}
              >
                Load sample
              </button>
            </div>

            <button className="btn-primary" type="submit" disabled={loading}>
              {loading ? "Classifying..." : "Classify Text"}
            </button>
          </div>
        </form>

        {error && <div className="error-box">{error}</div>}

        {result && (
          <div className="result-box">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", flexWrap: "wrap", gap: "0.5rem" }}>
              <div>
                <div className="kpi-label">Predicted Ministry</div>
                <div className="kpi-value accent" style={{ marginTop: "0.15rem" }}>
                  {result.predicted_ministry}
                </div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div className="kpi-label">Model Confidence</div>
                <div style={{ fontSize: "1.25rem", fontWeight: 700, color: "var(--navy)" }}>
                  {(result.confidence * 100).toFixed(2)}%
                </div>
              </div>
            </div>

            <p className="fig-note" style={{ marginTop: "0.35rem", marginBottom: "0.85rem" }}>
              Model: <strong>{result.model}</strong> &middot; Detected script:{" "}
              <strong>{result.detected_language}</strong> &middot; Tokens after stopword removal:{" "}
              <strong>{result.token_count}</strong>
              {result.used_transliteration ? " · Gurmukhi→Devanagari transliteration applied" : ""}
            </p>

            <div>
              {result.probabilities.slice(0, 5).map((p) => (
                <div className="bar-row" key={p.ministry} style={{ marginBottom: "0.4rem" }}>
                  <div className="bar-label">{p.ministry}</div>
                  <div className="bar-track">
                    <div className="bar-fill ml" style={{ width: `${Math.max(p.probability * 100, 1)}%` }} />
                  </div>
                  <div className="bar-val">{(p.probability * 100).toFixed(1)}%</div>
                </div>
              ))}
            </div>
          </div>
        )}

        <p className="fig-note" style={{ marginTop: "1rem" }}>
          <strong>Integration note:</strong> No pre-serialized <code>.pkl</code>/<code>.joblib</code> file was saved in the repository, so{" "}
          <code>frontend/backend/app.py</code> fits the exact reported <code>BoW + ComplementNB(alpha=1.0)</code> pipeline on{" "}
          <code>hindi_train.csv</code> at startup (~0.3 s) using the existing <code>text_utils.py</code> preprocessing module.
        </p>
      </div>
    </section>
  );
}

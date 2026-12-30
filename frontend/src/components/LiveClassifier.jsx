import { useEffect, useState } from "react";
import ComplaintLetterGenerator from "./ComplaintLetterGenerator/ComplaintLetterGenerator.jsx";
import ExplainabilityPanel from "./ExplainabilityPanel/ExplainabilityPanel.jsx";
import FeedbackWidget from "./FeedbackWidget/FeedbackWidget.jsx";
import LanguageSelector from "./LanguageSelector/LanguageSelector.jsx";
import VoiceComplaintInput from "./VoiceComplaintInput/VoiceComplaintInput.jsx";
import { fetchExplanation, fetchPrediction } from "../services/explainabilityService.js";
import { detectLanguage } from "../services/languageService.js";

const SAMPLES = {
  auto: "Mere gaon mein sadak ki halat bahut kharab hai aur pichle 3 saal se marammat nahi hui hai.",
  hi: "खरीफ फसलों की बुवाई और सिंचाई सहायता बढ़ाने के लिए किसानों को न्यूनतम समर्थन मूल्य तथा उर्वरक सब्सिडी का सीधा लाभ दिया जाएगा।",
  pa: "ਕਿਸਾਨਾਂ ਦੀ ਆਮਦਨ ਵਧਾਉਣ ਲਈ ਫ਼ਸਲਾਂ ਦੀ ਖ਼ਰੀਦ ਅਤੇ ਬੀਜ ਸਬਸਿਡੀ ਦੀ ਨਵੀਂ ਯੋਜਨਾ ਲਾਗੂ ਕੀਤੀ ਜਾਵੇਗੀ।",
  "hi-Latn": "Mere gaon mein sadak ki halat bahut kharab hai aur hospital mein dawaiyan nahi mil rahi hain.",
  "pa-Latn": "Sade pind di sadak bahut kharab hai ate kisanon nu bijli te paani di samasya aa rahi hai.",
  mixed: "Humare district hospital mein doctors aur medicines ki kami hai, please action lein.",
};

export default function LiveClassifier() {
  const [inputMode, setInputMode] = useState("type"); // type | voice
  const [language, setLanguage] = useState("auto");
  const [normalizationMethod, setNormalizationMethod] = useState("language_aware");
  const [text, setText] = useState("");
  const [voiceOrigin, setVoiceOrigin] = useState("");
  const [detected, setDetected] = useState(null);
  const [result, setResult] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [showNormalized, setShowNormalized] = useState(false);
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

  // Debounced live script/language detection while typing
  useEffect(() => {
    const trimmed = text.trim();
    if (trimmed.length < 4 || backend.state !== "online") {
      if (trimmed.length === 0) setDetected(null);
      return;
    }
    const timer = setTimeout(() => {
      detectLanguage(trimmed)
        .then((d) => setDetected(d))
        .catch(() => {});
    }, 300);
    return () => clearTimeout(timer);
  }, [text, backend.state]);

  async function handleClassify(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    setExplanation(null);
    if (text.trim().length < 10) {
      setError("Please enter at least 10 characters of Hindi, Punjabi, Hinglish, or Roman Punjabi text.");
      return;
    }
    setLoading(true);
    try {
      const [predData, expData] = await Promise.all([
        fetchPrediction(text, language, normalizationMethod),
        fetchExplanation(text, language, 10, normalizationMethod),
      ]);
      setResult(predData);
      setExplanation(expData);
      if (predData.detection_info) {
        setDetected(predData.detection_info);
      }
      if (predData.used_transliteration) {
        setShowNormalized(true);
      }
    } catch (err) {
      const message =
        err instanceof TypeError
          ? "Flask backend is not running at http://127.0.0.1:5000. Start frontend/backend/app.py to get real model predictions and explanations (no fake predictions are shown)."
          : err.message || "Classification request failed.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section>
      <div className="page-header">
        <h1>Live Classification</h1>
        <p>
          Classify complaints or press releases in <strong>Hindi (Devanagari)</strong>,{" "}
          <strong>Punjabi (Gurmukhi)</strong>, <strong>Hinglish (Roman Hindi)</strong>, or{" "}
          <strong>Roman Punjabi</strong> using the winning <strong>BoW + ComplementNB (alpha=1.0)</strong>{" "}
          pipeline with exact feature-contribution explanations.
        </p>
      </div>

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", marginBottom: "1rem" }}>
          <h2 style={{ marginBottom: 0 }}>Enter Release Text or Complaint</h2>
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

        <div className="segmented" role="group" aria-label="Input mode selector" style={{ marginBottom: "1rem" }}>
          <button
            type="button"
            className={inputMode === "type" ? "active" : ""}
            onClick={() => setInputMode("type")}
          >
            Type Complaint
          </button>
          <button
            type="button"
            className={inputMode === "voice" ? "active" : ""}
            onClick={() => setInputMode("voice")}
          >
            Speak Complaint (Voice)
          </button>
        </div>

        {inputMode === "voice" && (
          <VoiceComplaintInput
            onTranscriptCommit={(transcript) => {
              setVoiceOrigin(transcript);
              setText(transcript);
              setError("");
              setResult(null);
              setExplanation(null);
            }}
            onLanguageHint={(hint) => {
              if (hint) setLanguage(hint);
            }}
            disabled={loading}
          />
        )}

        <form onSubmit={handleClassify}>
          <label className="form-label" htmlFor="classify-text">
            {inputMode === "voice"
              ? "Review & edit transcript before submitting"
              : "Hindi, Punjabi, Hinglish, or Roman Punjabi text"}
          </label>
          {voiceOrigin && voiceOrigin !== text.trim() && (
            <div className="fig-note" style={{ marginTop: 0, marginBottom: "0.35rem" }}>
              Transcript edited by user — your edited text will be used for classification.
            </div>
          )}
          <textarea
            id="classify-text"
            className="textarea"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="यहाँ हिंदी, ਪੰਜਾਬੀ, Hinglish, ya Roman Punjabi mein apni shikayat likhein..."
          />

          <LanguageSelector
            value={language}
            onChange={setLanguage}
            detected={detected}
            normalizationMethod={normalizationMethod}
            onMethodChange={setNormalizationMethod}
          />

          <div className="controls-row">
            <button
              type="button"
              className="btn-ghost"
              onClick={() => {
                setText(SAMPLES[language] || SAMPLES.auto);
                setError("");
                setResult(null);
                setExplanation(null);
              }}
            >
              Load sample ({language === "auto" ? "Hinglish" : language})
            </button>

            <button className="btn-primary" type="submit" disabled={loading}>
              {loading ? "Classifying & Explaining..." : "Classify & Explain"}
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
                <div className="kpi-label">Comparative Score (Uncalibrated)</div>
                <div style={{ fontSize: "1.25rem", fontWeight: 700, color: "var(--navy)" }}>
                  {(result.confidence * 100).toFixed(2)}%
                </div>
              </div>
            </div>

            <p className="fig-note" style={{ marginTop: "0.35rem", marginBottom: "0.65rem" }}>
              Model: <strong>{result.model}</strong> ({result.model_version}) &middot; Raw score:{" "}
              <strong>{result.decision_score?.toFixed(3)}</strong> &middot; Effective language:{" "}
              <strong>{result.effective_language || result.detected_language}</strong> &middot; Pipeline:{" "}
              <strong>{result.normalization_method}</strong> &middot; Tokens:{" "}
              <strong>{result.token_count}</strong>
            </p>

            {/* Expandable Original vs Normalized text preview */}
            {result.used_transliteration && (
              <div style={{ marginBottom: "0.85rem" }}>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setShowNormalized((v) => !v)}
                  aria-expanded={showNormalized}
                >
                  {showNormalized ? "Hide Original vs Normalized Text" : "Show Original vs Normalized Text"}
                </button>
                {showNormalized && (
                  <div className="norm-preview-box">
                    <div>
                      <div className="kpi-label">Original Input</div>
                      <p>{result.original_text}</p>
                    </div>
                    <div style={{ marginTop: "0.5rem" }}>
                      <div className="kpi-label">Normalized Model Input ({result.normalization_method})</div>
                      <p className="norm-dev">{result.normalized_text}</p>
                    </div>
                  </div>
                )}
              </div>
            )}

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

        {explanation && <ExplainabilityPanel explanation={explanation} />}

        {result && (
          <ComplaintLetterGenerator
            complaintText={text.trim()}
            predictedMinistry={result.predicted_ministry}
          />
        )}

        {result && <FeedbackWidget result={result} />}

        <p className="fig-note" style={{ marginTop: "1rem" }}>
          <strong>Integration note:</strong> No pre-serialized <code>.pkl</code>/<code>.joblib</code> file was saved in the repository, so{" "}
          <code>frontend/backend/app.py</code> fits the exact reported <code>BoW + ComplementNB(alpha=1.0)</code> pipeline on{" "}
          <code>hindi_train.csv</code> at startup (~0.3 s) using the existing <code>text_utils.py</code> preprocessing module.
        </p>
      </div>
    </section>
  );
}

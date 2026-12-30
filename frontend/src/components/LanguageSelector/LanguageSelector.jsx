export const LANGUAGE_OPTIONS = [
  { id: "auto", label: "Auto-Detect" },
  { id: "hi", label: "Hindi (देवनागरी)" },
  { id: "pa", label: "Punjabi (ਗੁਰਮੁਖੀ)" },
  { id: "hi-Latn", label: "Hinglish (Roman)" },
  { id: "pa-Latn", label: "Roman Punjabi" },
  { id: "mixed", label: "Mixed" },
];

export default function LanguageSelector({
  value,
  onChange,
  detected,
  normalizationMethod,
  onMethodChange,
}) {
  const showMethod =
    value === "hi-Latn" ||
    value === "pa-Latn" ||
    value === "mixed" ||
    (value === "auto" &&
      detected &&
      ["hi-Latn", "pa-Latn", "mixed", "en"].includes(detected.detected_language));

  return (
    <div className="lang-selector-wrap">
      <div className="lang-pills" role="group" aria-label="Script and language selector">
        {LANGUAGE_OPTIONS.map((opt) => (
          <button
            key={opt.id}
            type="button"
            className={`lang-pill ${value === opt.id ? "active" : ""}`}
            onClick={() => onChange(opt.id)}
          >
            {opt.label}
          </button>
        ))}
      </div>

      {detected && detected.detected_language !== "unknown" && (
        <div className="lang-meta-row">
          <span className="badge badge-indigo">
            Detected: {detected.language_label || detected.detected_language}
          </span>
          <span className="fig-note" style={{ marginTop: 0 }}>
            Script: <strong>{detected.detected_script}</strong> &middot; Uncertainty:{" "}
            <strong>{detected.uncertainty}</strong> (heuristic score{" "}
            {Number(detected.heuristic_score || 0).toFixed(2)}, uncalibrated)
          </span>
          {value === "auto" && detected.detected_language !== value && (
            <span className="fig-note" style={{ marginTop: 0 }}>
              Wrong detection? Click a pill above to override.
            </span>
          )}
        </div>
      )}

      {showMethod && (
        <div className="lang-method-row">
          <span className="form-label" style={{ marginBottom: 0 }}>
            Roman Normalization Strategy:
          </span>
          <div className="segmented" role="group" aria-label="Normalization strategy">
            <button
              type="button"
              className={normalizationMethod === "language_aware" ? "active" : ""}
              onClick={() => onMethodChange("language_aware")}
            >
              Language-Aware (Approach B)
            </button>
            <button
              type="button"
              className={normalizationMethod === "transliteration" ? "active" : ""}
              onClick={() => onMethodChange("transliteration")}
            >
              Transliteration (Approach A)
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

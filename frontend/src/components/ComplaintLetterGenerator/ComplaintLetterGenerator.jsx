import { useState } from "react";
import { downloadLetterPdf, generateComplaintLetter } from "../../services/complaintService.js";

const OUTPUT_LANGS = [
  { id: "en", label: "English" },
  { id: "hi", label: "Hindi (हिन्दी)" },
  { id: "pa", label: "Punjabi (ਪੰਜਾਬੀ)" },
];

export default function ComplaintLetterGenerator({ complaintText, predictedMinistry }) {
  const [outputLanguage, setOutputLanguage] = useState("en");
  const [showApplicant, setShowApplicant] = useState(false);
  const [applicant, setApplicant] = useState({
    name: "",
    village: "",
    city: "",
    district: "",
    state: "",
    pin_code: "",
    contact: "",
    date: "",
    additional_details: "",
  });
  const [letterMeta, setLetterMeta] = useState(null);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(false);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");

  function updateField(key, value) {
    setApplicant((prev) => ({ ...prev, [key]: value }));
  }

  async function handleGenerate(langOverride) {
    const langToUse = langOverride || outputLanguage;
    setError("");
    setCopied(false);
    setLoading(true);
    try {
      const data = await generateComplaintLetter({
        complaintText,
        predictedMinistry,
        outputLanguage: langToUse,
        applicant,
      });
      setLetterMeta(data);
      setDraft(data.letter_text);
    } catch (err) {
      setError(err.message || "Failed to generate complaint letter.");
    } finally {
      setLoading(false);
    }
  }

  async function handleCopy() {
    if (!draft) return;
    try {
      await navigator.clipboard.writeText(draft);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setError("Could not access clipboard. Select the text and copy manually.");
    }
  }

  async function handleDownloadPdf() {
    if (!draft) return;
    setError("");
    setPdfLoading(true);
    try {
      await downloadLetterPdf(draft, `Complaint Draft — ${predictedMinistry}`);
    } catch (err) {
      setError(err.message || "PDF export failed.");
    } finally {
      setPdfLoading(false);
    }
  }

  function handlePrint() {
    const w = window.open("", "_blank", "width=800,height=900");
    if (!w) {
      setError("Popup blocked. Allow popups to use browser Print-to-PDF.");
      return;
    }
    const safe = draft
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
    w.document.write(
      `<!doctype html><html><head><meta charset="utf-8"><title>Complaint Draft</title>` +
      `<style>body{font-family:'Nirmala UI','Noto Sans Devanagari','Noto Sans Gurmukhi',sans-serif;padding:40px;line-height:1.6;white-space:pre-wrap;font-size:14px;color:#0f2942;}</style>` +
      `</head><body>${safe}</body></html>`
    );
    w.document.close();
    w.focus();
    w.print();
  }

  function handleClear() {
    setDraft("");
    setLetterMeta(null);
    setError("");
    setCopied(false);
  }

  return (
    <div className="letter-panel">
      <div className="xai-header">
        <div>
          <div className="kpi-label">Complaint Letter Generator &middot; Structured Template</div>
          <h3 className="xai-title">
            Draft Formal Grievance Letter ({predictedMinistry})
          </h3>
        </div>
        <span className="badge badge-indigo">Routing Suggestion &middot; Verify Authority</span>
      </div>

      <p className="fig-note" style={{ marginTop: "0.35rem" }}>
        Generates a structured draft preserving your exact complaint text. Missing personal details stay as editable placeholders — nothing is invented.
      </p>

      <div className="letter-controls">
        <div className="segmented" role="group" aria-label="Output letter language">
          {OUTPUT_LANGS.map((l) => (
            <button
              key={l.id}
              type="button"
              className={outputLanguage === l.id ? "active" : ""}
              onClick={() => setOutputLanguage(l.id)}
            >
              {l.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="btn-ghost"
          onClick={() => setShowApplicant((v) => !v)}
        >
          {showApplicant ? "Hide Optional Details" : "Add Optional Applicant Details"}
        </button>

        <button
          type="button"
          className="btn-primary"
          onClick={() => handleGenerate()}
          disabled={loading}
        >
          {loading ? "Generating..." : draft ? "Regenerate Letter" : "Generate Complaint Letter"}
        </button>
      </div>

      {showApplicant && (
        <div className="letter-form-grid">
          <input className="text-input" placeholder="Applicant Name (optional)" value={applicant.name} onChange={(e) => updateField("name", e.target.value)} />
          <input className="text-input" placeholder="Village / Locality (optional)" value={applicant.village} onChange={(e) => updateField("village", e.target.value)} />
          <input className="text-input" placeholder="City (optional)" value={applicant.city} onChange={(e) => updateField("city", e.target.value)} />
          <input className="text-input" placeholder="District (optional)" value={applicant.district} onChange={(e) => updateField("district", e.target.value)} />
          <input className="text-input" placeholder="State (optional)" value={applicant.state} onChange={(e) => updateField("state", e.target.value)} />
          <input className="text-input" placeholder="PIN Code (optional)" value={applicant.pin_code} onChange={(e) => updateField("pin_code", e.target.value)} />
          <input className="text-input" placeholder="Phone / Email (optional)" value={applicant.contact} onChange={(e) => updateField("contact", e.target.value)} />
          <input className="text-input" placeholder="Date (optional)" value={applicant.date} onChange={(e) => updateField("date", e.target.value)} />
          <input className="text-input letter-span-2" placeholder="Additional details (optional)" value={applicant.additional_details} onChange={(e) => updateField("additional_details", e.target.value)} />
        </div>
      )}

      {error && <div className="error-box" style={{ marginTop: "0.75rem" }}>{error}</div>}

      {draft && (
        <div className="letter-preview-wrap">
          <div className="letter-toolbar">
            <span className="badge badge-ok">
              {letterMeta?.factual_validation?.passed
                ? "Fact Preservation Verified"
                : "Review Carefully"}
            </span>
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              <button type="button" className="btn-ghost" onClick={handleCopy}>
                {copied ? "Copied!" : "Copy Letter"}
              </button>
              <button type="button" className="btn-ghost" onClick={handleDownloadPdf} disabled={pdfLoading}>
                {pdfLoading ? "Building PDF..." : "Download PDF"}
              </button>
              <button type="button" className="btn-ghost" onClick={handlePrint} title="Uses OS Unicode shaping for Hindi & Punjabi">
                Print / Save PDF
              </button>
              <button type="button" className="btn-ghost" onClick={handleClear}>
                Clear
              </button>
            </div>
          </div>

          <textarea
            className="letter-editor"
            aria-label="Editable complaint letter preview"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
          />

          <div className="letter-disclaimer">
            {letterMeta?.disclaimer ||
              "This is an AI-assisted complaint draft. Please verify the recipient and all details before submission."}
          </div>
        </div>
      )}
    </div>
  );
}

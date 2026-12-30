import { useEffect, useRef, useState } from "react";
import {
  VOICE_LANGUAGES,
  formatDuration,
  getSpeechRecognitionCtor,
  isVoiceSupported,
  mapSpeechError,
} from "../../services/voiceService.js";

export default function VoiceComplaintInput({
  onTranscriptCommit,
  onLanguageHint,
  disabled = false,
}) {
  const supported = isVoiceSupported();
  const [speechLang, setSpeechLang] = useState("hi-IN");
  const [status, setStatus] = useState("idle"); // idle | listening | stopped | error
  const [durationSec, setDurationSec] = useState(0);
  const [interimText, setInterimText] = useState("");
  const [rawTranscript, setRawTranscript] = useState("");
  const [error, setError] = useState("");

  const recognitionRef = useRef(null);
  const timerRef = useRef(null);
  const finalBufferRef = useRef("");

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (recognitionRef.current) {
        try {
          recognitionRef.current.abort();
        } catch {
          // ignore cleanup errors
        }
      }
    };
  }, []);

  function stopTimer() {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }

  function handleStart() {
    setError("");
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setStatus("error");
      setError(
        "Voice recognition is not supported in this browser. Use Google Chrome or Microsoft Edge, or switch to 'Type Complaint'."
      );
      return;
    }

    try {
      const recognition = new Ctor();
      recognition.lang = speechLang;
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.maxAlternatives = 1;

      finalBufferRef.current = "";
      setInterimText("");
      setDurationSec(0);
      setStatus("listening");

      const selectedOpt = VOICE_LANGUAGES.find((l) => l.code === speechLang);
      if (selectedOpt && onLanguageHint) {
        onLanguageHint(selectedOpt.targetLang);
      }

      timerRef.current = setInterval(() => {
        setDurationSec((d) => d + 1);
      }, 1000);

      recognition.onresult = (event) => {
        let interim = "";
        let finalized = finalBufferRef.current;
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const piece = event.results[i][0].transcript;
          if (event.results[i].isFinal) {
            finalized = `${finalized} ${piece}`.trim();
          } else {
            interim += piece;
          }
        }
        finalBufferRef.current = finalized;
        setRawTranscript(finalized);
        setInterimText(interim.trim());
      };

      recognition.onerror = (event) => {
        stopTimer();
        setStatus("error");
        setError(mapSpeechError(event.error));
      };

      recognition.onend = () => {
        stopTimer();
        setInterimText("");
        setStatus((prev) => (prev === "error" ? "error" : "stopped"));
        const combined = finalBufferRef.current.trim();
        if (combined && onTranscriptCommit) {
          onTranscriptCommit(combined);
        }
      };

      recognitionRef.current = recognition;
      recognition.start();
    } catch {
      stopTimer();
      setStatus("error");
      setError("Could not start microphone recording. Check browser permissions and try again.");
    }
  }

  function handleStop() {
    stopTimer();
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        setStatus("stopped");
      }
    }
  }

  function handleClear() {
    finalBufferRef.current = "";
    setRawTranscript("");
    setInterimText("");
    setDurationSec(0);
    setError("");
    setStatus("idle");
  }

  return (
    <div className="voice-panel">
      <div className="voice-top-row">
        <div>
          <div className="form-label" style={{ marginBottom: "0.2rem" }}>
            Speech Language (before recording)
          </div>
          <div className="lang-pills" role="group" aria-label="Voice language selector">
            {VOICE_LANGUAGES.map((opt) => (
              <button
                key={opt.code}
                type="button"
                className={`lang-pill ${speechLang === opt.code ? "active" : ""}`}
                disabled={status === "listening" || disabled}
                onClick={() => setSpeechLang(opt.code)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="voice-controls">
          {status !== "listening" ? (
            <button
              type="button"
              className="btn-primary voice-btn"
              onClick={handleStart}
              disabled={!supported || disabled}
            >
              <span className="mic-dot" aria-hidden="true" />
              {rawTranscript ? "Record Again" : "Start Recording"}
            </button>
          ) : (
            <button
              type="button"
              className="btn-stop"
              onClick={handleStop}
            >
              Stop ({formatDuration(durationSec)})
            </button>
          )}
          {rawTranscript && status !== "listening" && (
            <button type="button" className="btn-ghost" onClick={handleClear}>
              Clear
            </button>
          )}
        </div>
      </div>

      {/* Status & live indicator */}
      {status === "listening" && (
        <div className="voice-status listening" role="status" aria-live="polite">
          <span className="pulse-ring" aria-hidden="true" />
          Listening ({speechLang}) &middot; {formatDuration(durationSec)} — Speak clearly, then click Stop.
        </div>
      )}

      {interimText && (
        <div className="voice-interim">
          <strong>Live preview:</strong> {interimText}
        </div>
      )}

      {rawTranscript && status !== "listening" && (
        <div className="voice-captured">
          <div className="kpi-label">Original Speech Transcript (read-only reference)</div>
          <p>{rawTranscript}</p>
          <p className="fig-note" style={{ marginTop: "0.3rem" }}>
            Copied to the editable box below for review. SahiVibhag never auto-submits voice transcripts.
          </p>
        </div>
      )}

      {!supported && (
        <div className="error-box" style={{ marginTop: "0.65rem" }}>
          Browser Web Speech API is unavailable in this browser. Please use Google Chrome or Microsoft Edge for voice input, or switch to <strong>Type Complaint</strong>.
        </div>
      )}

      {error && (
        <div className="error-box" style={{ marginTop: "0.65rem" }}>
          {error}
        </div>
      )}

      <p className="fig-note" style={{ marginTop: "0.65rem" }}>
        <strong>Privacy notice:</strong> SahiVibhag does <strong>not</strong> record in the background and does <strong>not</strong> store raw audio on any server. Browser-native speech recognition processes audio transiently through your browser vendor&rsquo;s speech service. Punjabi (<code>pa-IN</code>) availability depends on browser/OS support.
      </p>
    </div>
  );
}

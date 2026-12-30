/**
 * Browser Web Speech API capability detection & helpers.
 * Zero raw audio is ever captured into app storage or sent to SahiVibhag backend.
 */

export const VOICE_LANGUAGES = [
  { code: "hi-IN", label: "Hindi (हिन्दी)", targetLang: "hi" },
  { code: "pa-IN", label: "Punjabi (ਪੰਜਾਬੀ)", targetLang: "pa" },
  { code: "en-IN", label: "Indian English / Hinglish", targetLang: "auto" },
];

export function getSpeechRecognitionCtor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

export function isVoiceSupported() {
  return Boolean(getSpeechRecognitionCtor());
}

export function formatDuration(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  const mins = String(Math.floor(s / 60)).padStart(2, "0");
  const secs = String(s % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

export function mapSpeechError(errorCode) {
  switch (errorCode) {
    case "not-allowed":
    case "service-not-allowed":
      return "Microphone permission was denied. Allow microphone access in your browser settings and try again.";
    case "no-speech":
      return "No speech was detected. Please speak clearly into the microphone and retry.";
    case "audio-capture":
      return "No microphone was found on this device. Please connect a microphone or switch to typing.";
    case "network":
      return "Network error during browser speech recognition. Check your connection or switch to typing.";
    case "language-not-supported":
      return "Selected language is not supported by this browser's speech recognition engine. Try Hindi (hi-IN), Indian English (en-IN), or type manually.";
    case "aborted":
      return "Recording was stopped before completion.";
    default:
      return `Speech recognition error (${errorCode || "unknown"}). You can retry or type your complaint manually.`;
  }
}

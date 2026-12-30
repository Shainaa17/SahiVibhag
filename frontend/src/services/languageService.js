export async function detectLanguage(text) {
  const res = await fetch("/api/detect-language", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Language detection failed.");
  }
  return data;
}

export async function normalizeInput(text, language = "auto", method = "language_aware") {
  const res = await fetch("/api/normalize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language, method }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Text normalization failed.");
  }
  return data;
}

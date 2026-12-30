export async function fetchPrediction(text, language = "auto", normalizationMethod = "language_aware") {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      language,
      normalization_method: normalizationMethod,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Classification request failed.");
  }
  return data;
}

export async function fetchExplanation(
  text,
  language = "auto",
  topK = 10,
  normalizationMethod = "language_aware"
) {
  const res = await fetch("/api/explain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      language,
      top_k: topK,
      normalization_method: normalizationMethod,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Explanation request failed.");
  }
  return data;
}

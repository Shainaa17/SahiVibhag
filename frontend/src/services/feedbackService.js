export async function submitFeedback(payload) {
  const res = await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Could not submit feedback.");
  }
  return data;
}

function adminHeaders(token, reviewerId = "admin") {
  return {
    "Content-Type": "application/json",
    "X-Admin-Token": token,
    "X-Reviewer-Id": reviewerId,
  };
}

export async function fetchAdminAnalytics(token) {
  const res = await fetch("/api/admin/analytics", { headers: adminHeaders(token) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Failed to load analytics.");
  return data;
}

export async function fetchReviewQueue(token) {
  const res = await fetch("/api/admin/review-queue", { headers: adminHeaders(token) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Failed to load review queue.");
  return data;
}

export async function postReviewAction(token, payload) {
  const res = await fetch("/api/admin/review", {
    method: "POST",
    headers: adminHeaders(token, payload.reviewer_id || "admin"),
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Review action failed.");
  return data;
}

export async function fetchUncertaintyQueue(token, strategy = "entropy") {
  const res = await fetch(`/api/admin/active-learning/uncertainty?strategy=${encodeURIComponent(strategy)}`, {
    headers: adminHeaders(token),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Failed to load uncertainty queue.");
  return data;
}

export async function fetchModels(token) {
  const res = await fetch("/api/admin/models", { headers: adminHeaders(token) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Failed to load model registry.");
  return data;
}

export async function createDatasetVersion(token, description) {
  const res = await fetch("/api/admin/datasets/create", {
    method: "POST",
    headers: adminHeaders(token),
    body: JSON.stringify({ description }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Dataset creation failed.");
  return data;
}

export async function trainCandidateModel(token, datasetVersion, alpha = 1.0) {
  const res = await fetch("/api/admin/models/train", {
    method: "POST",
    headers: adminHeaders(token),
    body: JSON.stringify({ dataset_version: datasetVersion, alpha }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Candidate training failed.");
  return data;
}

export async function promoteModelVersion(token, modelVersion, reason) {
  const res = await fetch("/api/admin/models/promote", {
    method: "POST",
    headers: adminHeaders(token),
    body: JSON.stringify({ model_version: modelVersion, reason }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Promotion failed.");
  return data;
}

export async function rollbackProductionModel(token, reason) {
  const res = await fetch("/api/admin/models/rollback", {
    method: "POST",
    headers: adminHeaders(token),
    body: JSON.stringify({ reason }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Rollback failed.");
  return data;
}

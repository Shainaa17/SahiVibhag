export async function generateComplaintLetter({
  complaintText,
  predictedMinistry,
  outputLanguage = "en",
  applicant = {},
}) {
  const res = await fetch("/api/generate-letter", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      complaint_text: complaintText,
      predicted_ministry: predictedMinistry,
      output_language: outputLanguage,
      applicant,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Could not generate complaint letter.");
  }
  return data;
}

export async function downloadLetterPdf(letterText, title = "SahiVibhag Complaint Draft") {
  const res = await fetch("/api/generate-letter-pdf", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ letter_text: letterText, title }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || "PDF generation failed.");
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "sahivibhag_complaint_draft.pdf";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

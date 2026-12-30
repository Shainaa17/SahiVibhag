# SahiVibhag 2.0 — API Documentation

Base URL (local development): `http://127.0.0.1:5000` (proxied from Vite dev server at `/api`).

---

## `GET /api/health`

Returns service health, active model metadata, and supported ministry classes.

### Response (`200 OK`)
```json
{
  "status": "ok",
  "model": "BoW + ComplementNB (alpha=1.0)",
  "model_version": "sahivibhag-cnb-v1.0",
  "train_samples": 897,
  "vocabulary_size": 12562,
  "classes": ["Agriculture", "Education", "Finance", "Health", "Labour", "Railways", "Road Transport", "Rural Development"],
  "note": "Fitted on hindi_train.csv at startup because no serialized .pkl/.joblib artifact exists in the repo."
}
```

---

## `POST /api/predict`

Classifies Hindi or Punjabi text using the exact winning `BoW + ComplementNB (alpha=1.0)` pipeline. Backward compatible with SahiVibhag 1.0.

### Request Body (`application/json`)
| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes | Minimum 10 characters of Hindi (Devanagari) or Punjabi (Gurmukhi) text. |
| `language` | string | No | `"hi"` (default) or `"pa"`. Punjabi transliteration also activates automatically if Gurmukhi script is detected. |

### Response (`200 OK`)
```json
{
  "predicted_ministry": "Railways",
  "confidence": 0.9987,
  "decision_score": 112.3456,
  "probabilities": [
    { "ministry": "Railways", "probability": 0.9987, "decision_score": 112.3456 }
  ],
  "detected_language": "hi",
  "selected_language": "hi",
  "used_transliteration": false,
  "token_count": 11,
  "model": "BoW + ComplementNB (alpha=1.0)",
  "model_version": "sahivibhag-cnb-v1.0",
  "score_calibration": "uncalibrated"
}
```

### Error Responses
- `400 Bad Request`: Invalid JSON, missing/non-string `text`, `text` shorter than 10 characters, or zero valid Indic tokens after preprocessing.

---

## `POST /api/explain`

Computes a deterministic, mathematically exact `ComplementNB` feature-contribution explanation for the same input and model version as `/api/predict`.

### Request Body (`application/json`)
| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes | Minimum 10 characters of Hindi or Punjabi text. |
| `language` | string | No | `"hi"` (default) or `"pa"`. |
| `top_k` | integer | No | Number of top features to return per list (`1`–`50`, default `10`). |

### Response (`200 OK`)
Key fields:
- `predicted_ministry`, `runner_up_ministry`, `model`, `model_version`
- `detected_language`, `selected_language`, `used_transliteration`, `token_count`, `active_feature_count`, `total_vocabulary_size`, `oov_token_estimate`
- `scores`: `{ decision_score, runner_up_score, score_margin, mean_other_score, mean_contrast_margin, normalized_comparative_score, calibration_status: "uncalibrated", note }`
- `supporting_features[]`: Active features with positive `margin_contribution` (favoring `predicted_ministry` over `runner_up_ministry`).
- `opposing_features[]`: Active features with negative `margin_contribution` (favoring `runner_up_ministry`).
- `top_words[]`, `top_phrases[]`: Top unigram and bigram contributions sorted by absolute margin contribution.
- `alternative_predictions[]`: All 8 ministries ranked with `decision_score`, `margin_vs_top`, and `normalized_comparative_score`.
- `human_readable_explanation`: Deterministic natural-language summary grounded in verified feature contributions.
- `faithfulness`: `{ method, actual_decision_score, reconstructed_decision_score, score_abs_error, actual_margin_vs_runner_up, reconstructed_margin_vs_runner_up, margin_abs_error, mean_contrast_abs_error, is_exact }`.
- `technical_explanation`: Exact sklearn formulas, weight definition, `prior_used_in_multiclass: false`, and active n-gram counts.

### Error Responses
- `400 Bad Request`: Invalid JSON, missing/non-string `text`, `text` shorter than 10 characters, non-integer `top_k`, or zero valid Indic tokens.

---

## `POST /api/detect-language`

Detects script and language across Devanagari Hindi (`hi`), Gurmukhi Punjabi (`pa`), Hinglish (`hi-Latn`), Roman Punjabi (`pa-Latn`), mixed-script (`mixed`), English (`en`), or `unknown`.

### Request Body (`application/json`)
| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes | Input text string. |

### Response (`200 OK`)
Returns `{ detected_language, language_label, detected_script, heuristic_score, uncertainty, detection_method, script_counts, roman_marker_scores, is_mixed_script, calibration_note }`.

---

## `POST /api/normalize`

Normalizes Roman Hindi, Roman Punjabi, or mixed text into Devanagari compatible with the trained `ComplementNB` classifier.

### Request Body (`application/json`)
| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes | Input text string. |
| `language` | string | No | `"auto"` (default), `"hi"`, `"pa"`, `"hi-Latn"`, `"pa-Latn"`, `"mixed"`, `"en"`. |
| `method` | string | No | `"language_aware"` (default, Approach B), `"transliteration"` (Approach A), or `"none"`. |

### Response (`200 OK`)
Returns `{ original_text, normalized_text, method, language, mapped_tokens, phonetic_fallback_tokens, preserved_entities, detection }`.

### Notes on `/api/predict` and `/api/explain`
Both endpoints now optionally accept `"language": "auto" | "hi" | "pa" | "hi-Latn" | "pa-Latn" | "mixed" | "en"` and `"normalization_method": "language_aware" | "transliteration" | "none"`, while remaining 100% backward compatible with Phase 0/1 requests.

---

## `GET /api/ministries`

Returns the exact 8 supported ministry labels and multilingual recipient metadata.

---

## `POST /api/generate-letter`

Generates a structured, factually faithful complaint draft in `en`, `hi`, or `pa`.

### Request Body (`application/json`)
| Field | Type | Required | Description |
|---|---|---|---|
| `complaint_text` | string | Yes | Minimum 10 characters (preserved verbatim). |
| `predicted_ministry` | string | Yes | Must match one of the exact 8 supported ministry labels. |
| `output_language` | string | No | `"en"` (default), `"hi"`, or `"pa"`. |
| `applicant` | object | No | Optional fields: `name`, `village`, `city`, `district`, `state`, `pin_code`, `contact`, `date`, `additional_details`. |

### Response (`200 OK`)
Returns `{ letter_text, predicted_ministry, official_ministry_name, output_language, generation_method, is_verified_authority: false, disclaimer, placeholders_used, sections_included, factual_validation }`.

---

## `POST /api/generate-letter-pdf`

Converts a letter draft into a downloadable A4 PDF (`application/pdf`) using ReportLab and `Nirmala.ttc` (when available).

### Request Body (`application/json`)
| Field | Type | Required | Description |
|---|---|---|---|
| `letter_text` | string | Yes | Draft text to render. |
| `title` | string | No | PDF heading/title. |

---

## `POST /api/feedback` (Public, Anonymous)

Submits citizen feedback on a prediction. Always stored with `status = "pending"` in SQLite (never auto-trains). Duplicates are rejected (`400`).

---

## Protected Admin API (`/api/admin/*`)

Requires header `X-Admin-Token` matching backend env var `SAHIVIBHAG_ADMIN_TOKEN`. Fails closed with `403` if unset and `401` if invalid.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/admin/analytics` | Persisted feedback counts, language distribution, top confusions |
| `GET` | `/api/admin/feedback` | List feedback (`?status=pending\|approved\|rejected&limit=100`) |
| `GET` | `/api/admin/review-queue` | Pending human review items |
| `POST` | `/api/admin/review` | Approve, reject, or correct feedback (creates audit row in `review_records`) |
| `GET` | `/api/admin/active-learning/uncertainty` | Ranked uncertain pending items (`?strategy=entropy\|margin\|least_confidence`) |
| `POST` | `/api/admin/datasets/create` | Export approved feedback into immutable CSV dataset version |
| `POST` | `/api/admin/models/train` | Train candidate ComplementNB on `hindi_train.csv` + dataset snapshot, evaluate on fixed benchmarks |
| `GET` | `/api/admin/models` | List model registry versions & metrics |
| `POST` | `/api/admin/models/promote` | Explicitly promote candidate version to `production` (logged) |
| `POST` | `/api/admin/models/rollback` | Restore previous production model version (logged) |

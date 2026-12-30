# SahiVibhag 2.0 — Security and Privacy Audit

**Date:** 2026-12-28

| Control | Status | Evidence / Detail |
|---|---|---|
| Admin endpoint access control | **PASS** | `/api/admin/*` requires `X-Admin-Token` matching `SAHIVIBHAG_ADMIN_TOKEN` via `hmac.compare_digest`. Fails closed with `403` when unset and `401` on invalid token. |
| Hardcoded secrets in frontend/backend | **PASS** | Verified via source scan — zero API keys, tokens, or passwords in repo. |
| SQL injection protection | **PASS** | All SQLite queries use parameterized `?` placeholders in `db.py` / services. |
| Input validation | **PASS** | Strict validation on text length, ministry labels (exact 8-label allowlist), languages, `top_k`, and JSON payloads. |
| Feedback anonymity & PII minimization | **PASS** | No name/phone/email required for feedback; optional notes truncated to 500 chars. |
| Voice privacy | **PASS** | Zero raw audio stored; zero background recording; explicit start/stop; browser vendor processing disclosed. |
| Dataset & model integrity | **PASS** | Original PIB CSVs and `hindi_test.csv` never mutated; feedback stored in separate SQLite DB; unverified feedback never auto-trains. |
| PDF generation safety | **PASS** | User text XML-escaped via `xml.sax.saxutils.escape` before ReportLab `Paragraph` rendering. |
| Production auth limitation | **DOCUMENTED** | Shared env-token (`SAHIVIBHAG_ADMIN_TOKEN`) is suitable for local/dev use only. Production requires RBAC / OAuth2, HTTPS termination, rate limiting, and restricted CORS origins. |

"""Mathematically faithful Explainable AI service for ComplementNB.

Mathematical basis (sklearn.naive_bayes.ComplementNB, Rennie et al., 2003):
------------------------------------------------------------------------
For multi-class classification (K > 1, norm=False, alpha=1.0), sklearn computes:
    comp_count[c, j] = sum_{c' != c} count[c', j] + alpha
    theta[c, j]      = comp_count[c, j] / sum_{j'} comp_count[c, j']
    w[c, j]          = feature_log_prob_[c, j] = -log(theta[c, j])   (for norm=False)

The exact class decision score returned by `_joint_log_likelihood(X)` is:
    score_c(x) = sum_{j: x_j > 0} x_j * w[c, j]   (no class prior added when K > 1)

Therefore:
1. Exact per-class feature contribution:
       contrib(c, j) = x_j * w[c, j]
       sum_j contrib(c, j) == score_c(x)   (to floating-point precision)

2. Exact margin contribution (predicted class c* vs runner-up class r):
       delta_margin(j) = x_j * (w[c*, j] - w[r, j])
       sum_j delta_margin(j) == score_{c*}(x) - score_r(x)
   - Positive delta_margin(j) > 0: feature j SUPPORTS c* over runner-up r.
   - Negative delta_margin(j) < 0: feature j OPPOSES c* (favors runner-up r).

3. Exact mean-contrast contribution (predicted class c* vs mean of all other classes):
       delta_mean(j) = x_j * (w[c*, j] - mean_{c != c*} w[c, j])
       sum_j delta_mean(j) == score_{c*}(x) - mean_{c != c*} score_c(x)

4. Normalized comparative scores:
   `predict_proba(X)` returns softmax(score_c(x)), which is an UNCALIBRATED
   comparative score, not a calibrated posterior probability.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from services.model_service import ModelBundle, PreparedInput


def _format_feature_item(
    feature: str,
    idx: int,
    count: float,
    pred_weight: float,
    runner_up_weight: float,
    mean_other_weight: float,
) -> dict[str, Any]:
    ngram_type = "bigram" if " " in feature else "unigram"
    margin_contrib = float(count * (pred_weight - runner_up_weight))
    mean_contrib = float(count * (pred_weight - mean_other_weight))
    raw_class_contrib = float(count * pred_weight)
    return {
        "feature": feature,
        "feature_index": int(idx),
        "ngram_type": ngram_type,
        "count": float(count),
        "raw_class_contribution": round(raw_class_contrib, 6),
        "margin_contribution": round(margin_contrib, 6),
        "mean_contrast_contribution": round(mean_contrib, 6),
        "weight_predicted": round(float(pred_weight), 6),
        "weight_runner_up": round(float(runner_up_weight), 6),
        "direction": "support" if margin_contrib >= 0 else "oppose",
    }


def _build_human_readable_explanation(
    predicted_ministry: str,
    runner_up_ministry: str,
    score_margin: float,
    supporting: list[dict[str, Any]],
    opposing: list[dict[str, Any]],
    used_transliteration: bool,
    active_feature_count: int,
) -> str:
    if active_feature_count == 0:
        return (
            f"None of the input tokens matched the trained vocabulary. "
            f"The model defaulted to '{predicted_ministry}' with zero margin against '{runner_up_ministry}'."
        )

    parts = [
        f"The ComplementNB model selected '{predicted_ministry}' over runner-up "
        f"'{runner_up_ministry}' by a raw decision-score margin of {score_margin:.4f}."
    ]

    if supporting:
        sup_terms = ", ".join(f"'{item['feature']}'" for item in supporting[:4])
        parts.append(
            f"The strongest supporting terms were {sup_terms}, which appear more rarely "
            f"in the complement (other ministries) for '{predicted_ministry}' than for '{runner_up_ministry}'."
        )

    if opposing:
        opp_terms = ", ".join(f"'{item['feature']}'" for item in opposing[:3])
        parts.append(
            f"Opposing terms such as {opp_terms} slightly favored '{runner_up_ministry}'."
        )

    if used_transliteration:
        parts.append(
            "Gurmukhi-to-Devanagari script transliteration was applied prior to matching the Hindi vocabulary."
        )

    parts.append(
        "Note: normalized comparative scores are softmax transformations of raw log-complement scores "
        "and are NOT calibrated probabilities."
    )
    return " ".join(parts)


def explain_prediction(
    bundle: ModelBundle,
    prepared: PreparedInput,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute a mathematically exact ComplementNB explanation for a PreparedInput."""
    clf = bundle.classifier
    classes = bundle.classes
    X = prepared.vector
    W = clf.feature_log_prob_  # shape: (K, V), exact sklearn ComplementNB weights
    k_classes = len(classes)

    # Exact model scores from sklearn
    jll = clf._joint_log_likelihood(X)[0]
    norm_scores = clf.predict_proba(X)[0]
    order = np.argsort(jll)[::-1]

    top_idx = int(order[0])
    runner_up_idx = int(order[1]) if k_classes > 1 else top_idx
    predicted_ministry = classes[top_idx]
    runner_up_ministry = classes[runner_up_idx]

    actual_score = float(jll[top_idx])
    runner_up_score = float(jll[runner_up_idx])
    actual_margin = float(actual_score - runner_up_score)

    other_mask = np.ones(k_classes, dtype=bool)
    if k_classes > 1:
        other_mask[top_idx] = False
    mean_other_weights = W[other_mask].mean(axis=0)
    mean_other_score = float(jll[other_mask].mean())
    actual_mean_contrast = float(actual_score - mean_other_score)

    # Extract active non-zero features in the sparse input vector
    row = X.tocsr()
    active_indices = row.indices
    active_counts = row.data.astype(float)

    items: list[dict[str, Any]] = []
    reconstructed_score = 0.0
    reconstructed_margin = 0.0
    reconstructed_mean_contrast = 0.0

    for idx, count in zip(active_indices, active_counts):
        w_pred = float(W[top_idx, idx])
        w_run = float(W[runner_up_idx, idx])
        w_mean_other = float(mean_other_weights[idx])

        reconstructed_score += count * w_pred
        reconstructed_margin += count * (w_pred - w_run)
        reconstructed_mean_contrast += count * (w_pred - w_mean_other)

        items.append(
            _format_feature_item(
                feature=str(bundle.feature_names[idx]),
                idx=int(idx),
                count=float(count),
                pred_weight=w_pred,
                runner_up_weight=w_run,
                mean_other_weight=w_mean_other,
            )
        )

    # Sort supporting (positive margin) and opposing (negative margin)
    supporting = sorted(
        [it for it in items if it["margin_contribution"] > 0],
        key=lambda x: x["margin_contribution"],
        reverse=True,
    )
    opposing = sorted(
        [it for it in items if it["margin_contribution"] < 0],
        key=lambda x: x["margin_contribution"],
    )

    top_words = sorted(
        [it for it in items if it["ngram_type"] == "unigram"],
        key=lambda x: abs(x["margin_contribution"]),
        reverse=True,
    )[:top_k]
    top_phrases = sorted(
        [it for it in items if it["ngram_type"] == "bigram"],
        key=lambda x: abs(x["margin_contribution"]),
        reverse=True,
    )[:top_k]

    alternative_predictions = [
        {
            "rank": rank + 1,
            "ministry": classes[int(i)],
            "decision_score": round(float(jll[int(i)]), 6),
            "margin_vs_top": round(float(jll[int(i)] - actual_score), 6),
            "normalized_comparative_score": round(float(norm_scores[int(i)]), 6),
        }
        for rank, i in enumerate(order)
    ]

    # Exact verification check
    score_abs_error = float(abs(reconstructed_score - actual_score))
    margin_abs_error = float(abs(reconstructed_margin - actual_margin))
    mean_contrast_abs_error = float(abs(reconstructed_mean_contrast - actual_mean_contrast))

    explanation_text = _build_human_readable_explanation(
        predicted_ministry=predicted_ministry,
        runner_up_ministry=runner_up_ministry,
        score_margin=actual_margin,
        supporting=supporting,
        opposing=opposing,
        used_transliteration=prepared.used_transliteration,
        active_feature_count=len(items),
    )

    return {
        "predicted_ministry": predicted_ministry,
        "runner_up_ministry": runner_up_ministry,
        "model": bundle.model_name,
        "model_version": bundle.model_version,
        "detected_language": prepared.detected_language,
        "effective_language": prepared.effective_language,
        "selected_language": prepared.selected_language,
        "used_transliteration": prepared.used_transliteration,
        "normalization_method": prepared.normalization_method,
        "original_text": prepared.raw_text,
        "normalized_text": prepared.model_input,
        "token_count": len(prepared.tokens),
        "active_feature_count": len(items),
        "total_vocabulary_size": bundle.n_features,
        "oov_token_estimate": max(0, len(set(prepared.tokens)) - len([it for it in items if it["ngram_type"] == "unigram"])),
        "scores": {
            "decision_score": round(actual_score, 6),
            "runner_up_score": round(runner_up_score, 6),
            "score_margin": round(actual_margin, 6),
            "mean_other_score": round(mean_other_score, 6),
            "mean_contrast_margin": round(actual_mean_contrast, 6),
            "normalized_comparative_score": round(float(norm_scores[top_idx]), 6),
            "calibration_status": "uncalibrated",
            "note": (
                "decision_score is ComplementNB's raw additive log-complement score "
                "(sum of x_j * feature_log_prob_[c, j]). normalized_comparative_score is "
                "its softmax across classes and is NOT a calibrated probability."
            ),
        },
        "supporting_features": supporting[:top_k],
        "opposing_features": opposing[:top_k],
        "top_words": top_words,
        "top_phrases": top_phrases,
        "alternative_predictions": alternative_predictions,
        "human_readable_explanation": explanation_text,
        "faithfulness": {
            "method": "exact_complement_nb_additive_decomposition",
            "actual_decision_score": round(actual_score, 10),
            "reconstructed_decision_score": round(reconstructed_score, 10),
            "score_abs_error": score_abs_error,
            "actual_margin_vs_runner_up": round(actual_margin, 10),
            "reconstructed_margin_vs_runner_up": round(reconstructed_margin, 10),
            "margin_abs_error": margin_abs_error,
            "mean_contrast_abs_error": mean_contrast_abs_error,
            "is_exact": bool(score_abs_error < 1e-7 and margin_abs_error < 1e-7),
        },
        "technical_explanation": {
            "classifier": "sklearn.naive_bayes.ComplementNB(alpha=1.0, norm=False)",
            "vectorizer": "CountVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)",
            "decision_formula": "score_c(x) = sum_{j: x_j > 0} x_j * feature_log_prob_[c, j]",
            "weight_definition": "feature_log_prob_[c, j] = -log((sum_{c'!=c} N_{c',j} + alpha) / sum_{j'} (sum_{c'!=c} N_{c',j'} + alpha))",
            "margin_formula": "delta_j(c*, r) = x_j * (feature_log_prob_[c*, j] - feature_log_prob_[r, j])",
            "prior_used_in_multiclass": False,
            "features_used": "word unigrams and bigrams (Indic-safe regex tokenizer)",
            "total_active_unigrams": len([it for it in items if it["ngram_type"] == "unigram"]),
            "total_active_bigrams": len([it for it in items if it["ngram_type"] == "bigram"]),
        },
    }

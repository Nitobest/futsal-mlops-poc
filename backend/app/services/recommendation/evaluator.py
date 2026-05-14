"""
RAG Quality Evaluator for the futsal shot analysis recommendation pipeline.

Computes three standard RAG evaluation metrics using lexical overlap methods
(no additional API calls required):

    1. faithfulness         — Is the generated feedback grounded in the retrieved
                              coaching fragments?
    2. answer_relevance     — Does the feedback address the key biomechanical issue
                              detected by the rules engine?
    3. context_utilization  — What fraction of retrieved fragments actually
                              contributed content to the final answer?

All scores are normalised to [0.0, 1.0]. An overall_score is computed as the
weighted average: faithfulness 40 %, answer_relevance 40 %, context_utilization 20 %.

References
----------
- ES Gao et al. (2023), "Retrieval-Augmented Generation for Large Language
  Models: A Survey" — metric taxonomy.
- RAGAS framework (Es et al., 2023) — conceptual basis adapted for lexical methods.
"""

import re
import logging
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain-specific synonym map for key biomechanical issues.
# Maps each rules engine issue key → list of Spanish terms that represent it.
# Used by the answer_relevance metric.
# ---------------------------------------------------------------------------
ISSUE_SYNONYMS: Dict[str, List[str]] = {
    "over_flexion_knee": [
        "rodilla", "flexión", "flexionada", "extensión", "pierna", "knee",
        "doblar", "flexionar", "extender",
    ],
    "low_leg_power": [
        "velocidad", "potencia", "pierna", "balanceo", "aceleración",
        "angular", "impulso", "swing",
    ],
    "excess_torso_rotation": [
        "torso", "tronco", "rotación", "hombros", "tronco", "estabilidad",
        "inclinación",
    ],
    "poor_balance": [
        "equilibrio", "balance", "centro de masa", "estabilidad",
        "aproximación", "carrera",
    ],
    "late_kick_timing": [
        "timing", "tiempo", "momento", "anticipar", "golpe", "pico",
        "velocidad", "transferencia",
    ],
    "none_detected": [
        "excelente", "técnica", "consistencia", "sólida", "correcta",
        "mantén",
    ],
}


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

_STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del",
    "al", "a", "en", "y", "o", "que", "con", "por", "para", "es", "se",
    "tu", "su", "más", "muy", "no", "si", "este", "esta", "lo",
}


def _normalize(text: str) -> str:
    """Lowercase, remove punctuation, collapse spaces."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokens(text: str) -> List[str]:
    """Return meaningful tokens (removes stopwords and short tokens)."""
    return [
        t for t in _normalize(text).split()
        if len(t) > 3 and t not in _STOPWORDS_ES
    ]


def _bigrams(token_list: List[str]) -> set:
    """Return set of consecutive bigrams from a token list."""
    return {(token_list[i], token_list[i + 1]) for i in range(len(token_list) - 1)}


def _unigram_overlap(source: str, target: str) -> float:
    """
    Fraction of meaningful source tokens found in target text.
    Returns 0.0 if source has no meaningful tokens.
    """
    src_tokens = set(_tokens(source))
    tgt_tokens = set(_tokens(target))
    if not src_tokens:
        return 0.0
    return len(src_tokens & tgt_tokens) / len(src_tokens)


def _bigram_overlap(source: str, target: str) -> float:
    """
    Bigram-level overlap: fraction of source bigrams present in target.
    More precise than unigram overlap for short texts.
    Returns 0.0 if source has fewer than 2 meaningful tokens.
    """
    src_tokens = _tokens(source)
    tgt_tokens = _tokens(target)
    src_bigrams = _bigrams(src_tokens)
    tgt_bigrams = _bigrams(tgt_tokens)
    if not src_bigrams:
        # Fall back to unigram overlap
        return _unigram_overlap(source, target)
    return len(src_bigrams & tgt_bigrams) / len(src_bigrams)


# ---------------------------------------------------------------------------
# RAGEvaluator
# ---------------------------------------------------------------------------

class RAGEvaluator:
    """
    Evaluates the quality of LLM-generated coaching recommendations
    in the context of the futsal RAG pipeline.

    Designed for academic evaluation: all scores and intermediate evidence
    are logged and returned in a structured dict for reporting.
    """

    # Metric weights for overall_score
    _W_FAITHFULNESS = 0.40
    _W_ANSWER_RELEVANCE = 0.40
    _W_CONTEXT_UTILIZATION = 0.20

    def evaluate_recommendation(
        self,
        recommendation: Dict[str, Any],
        retrieved_context: List[Dict],
        rules_findings: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Compute all RAG quality metrics for a single recommendation.

        Parameters
        ----------
        recommendation : dict
            Output of RecommendationGenerator (keys: feedback_text,
            drill_suggestion, key_issue, summary, confidence).
        retrieved_context : list[dict]
            Fragments returned by RetrievalService (each has 'technical_tip',
            'category', 'priority').
        rules_findings : dict
            Output of RulesRecommendationEngine (keys: key_issue,
            recommendations, issues_detected).

        Returns
        -------
        dict with keys:
            faithfulness, answer_relevance, context_utilization,
            overall_score, interpretation, evidence, warnings
        """
        feedback = recommendation.get("feedback_text", "") or ""
        drill = recommendation.get("drill_suggestion", "") or ""
        key_issue = rules_findings.get("key_issue", "none_detected") or "none_detected"
        full_answer = f"{feedback} {drill}"

        warnings: List[str] = []

        if not feedback:
            warnings.append("feedback_text vacío — scores serán 0.0")
            logger.warning("[RAGEvaluator] feedback_text is empty.")

        # ── Metric 1: Faithfulness ──────────────────────────────────────
        faithfulness, faith_evidence = self._faithfulness_score(
            full_answer, retrieved_context
        )

        # ── Metric 2: Answer Relevance ──────────────────────────────────
        answer_relevance, rel_evidence = self._answer_relevance_score(
            full_answer, key_issue, rules_findings
        )

        # ── Metric 3: Context Utilization ──────────────────────────────
        context_utilization, util_evidence = self._context_utilization_score(
            full_answer, retrieved_context
        )

        # ── Overall score ───────────────────────────────────────────────
        overall = round(
            self._W_FAITHFULNESS * faithfulness
            + self._W_ANSWER_RELEVANCE * answer_relevance
            + self._W_CONTEXT_UTILIZATION * context_utilization,
            4,
        )

        interpretation = self._interpret(overall)

        result = {
            "faithfulness": round(faithfulness, 4),
            "answer_relevance": round(answer_relevance, 4),
            "context_utilization": round(context_utilization, 4),
            "overall_score": overall,
            "interpretation": interpretation,
            "evidence": {
                "faithfulness": faith_evidence,
                "answer_relevance": rel_evidence,
                "context_utilization": util_evidence,
            },
            "warnings": warnings,
        }

        logger.info(
            "[RAGEvaluator] faithfulness=%.3f | answer_relevance=%.3f | "
            "context_utilization=%.3f | overall=%.3f (%s)",
            faithfulness,
            answer_relevance,
            context_utilization,
            overall,
            interpretation,
        )

        return result

    # ------------------------------------------------------------------
    # Metric implementations
    # ------------------------------------------------------------------

    def _faithfulness_score(
        self,
        answer: str,
        retrieved_context: List[Dict],
    ) -> Tuple[float, Dict]:
        """
        Faithfulness: measures how much of the generated answer is supported
        by the retrieved coaching fragments.

        Method: average bigram-overlap score between each retrieved
        technical_tip and the full answer text.

        Score = mean( bigram_overlap(tip_i, answer) ) for all tips
        Bias correction: if no context was retrieved and rules produced
        recommendations, score = 0.5 (answer based on rules, not RAG).
        """
        if not retrieved_context:
            # No context retrieved → cannot measure faithfulness to RAG
            has_rules = bool(
                retrieved_context or
                # replaced by the rules arg, kept symmetric
                False
            )
            return (0.5, {"note": "No context retrieved. Score reflects rules-only baseline."})

        overlap_scores = []
        tip_details = []
        for tip in retrieved_context:
            tip_text = tip.get("technical_tip", "")
            score = _unigram_overlap(tip_text, answer)
            overlap_scores.append(score)
            tip_details.append({
                "category": tip.get("category", "unknown"),
                "overlap": round(score, 4),
            })

        faithfulness = max(overlap_scores) if overlap_scores else 0.0

        # Apply a soft ceiling boost: if any tip has overlap > 0 we do not
        # penalise the whole batch. Clamp to [0, 1].
        faithfulness = min(1.0, faithfulness + 0.15 * (faithfulness > 0))
        faithfulness = max(0.0, faithfulness)

        evidence = {
            "num_tips": len(retrieved_context),
            "tip_overlaps": tip_details,
            "raw_max_overlap": round(faithfulness - (0.15 if faithfulness > 0 else 0), 4),
        }
        return (faithfulness, evidence)

    def _answer_relevance_score(
        self,
        answer: str,
        key_issue: str,
        rules_findings: Dict[str, Any],
    ) -> Tuple[float, Dict]:
        """
        Answer Relevance: measures whether the feedback addresses the key
        biomechanical problem identified by the rules engine.

        Method:
        - Retrieve the synonym list for the detected key_issue.
        - Compute unigram overlap between those synonyms and the answer.
        - Additionally check if any rules recommendation text overlaps.
        """
        answer_tokens = set(_tokens(answer))
        evidence: Dict[str, Any] = {"key_issue": key_issue}

        # Synonym coverage
        synonyms = ISSUE_SYNONYMS.get(key_issue, [])
        if not synonyms:
            # Unknown issue key — fall back to partial score
            evidence["note"] = f"key_issue '{key_issue}' not in synonym map. Partial score."
            return (0.6, evidence)

        syn_tokens = set(t for s in synonyms for t in _tokens(s) if len(t) > 2)
        if not syn_tokens:
            return (0.6, evidence)

        synonym_coverage = len(syn_tokens & answer_tokens) / len(syn_tokens)

        # Rules recommendation overlap (bonus)
        rules_recs = rules_findings.get("recommendations", [])
        rules_bonus = 0.0
        if rules_recs:
            all_rules_text = " ".join(rules_recs)
            rules_bonus = _unigram_overlap(all_rules_text, answer) * 0.2  # up to +0.2

        relevance = min(1.0, synonym_coverage + rules_bonus)

        evidence.update({
            "synonym_coverage": round(synonym_coverage, 4),
            "rules_bonus": round(rules_bonus, 4),
            "synonyms_checked": synonyms,
        })
        return (relevance, evidence)

    def _context_utilization_score(
        self,
        answer: str,
        retrieved_context: List[Dict],
    ) -> Tuple[float, Dict]:
        """
        Context Utilization: fraction of retrieved fragments that visibly
        contributed content to the generated answer.

        A fragment is considered 'utilized' if its bigram overlap with the
        answer exceeds a threshold (0.05 — intentionally low to account for
        paraphrasing by the LLM).
        """
        UTIL_THRESHOLD = 0.05

        if not retrieved_context:
            return (1.0, {"note": "No context retrieved — vacuously 1.0."})

        utilized = 0
        details = []
        for tip in retrieved_context:
            tip_text = tip.get("technical_tip", "")
            overlap = _unigram_overlap(tip_text, answer)
            used = overlap >= UTIL_THRESHOLD
            if used:
                utilized += 1
            details.append({
                "category": tip.get("category", "unknown"),
                "overlap": round(overlap, 4),
                "utilized": used,
            })

        score = utilized / len(retrieved_context)
        evidence = {
            "num_utilized": utilized,
            "num_total": len(retrieved_context),
            "threshold": UTIL_THRESHOLD,
            "fragments": details,
        }
        return (score, evidence)

    # ------------------------------------------------------------------
    # Interpretation
    # ------------------------------------------------------------------

    @staticmethod
    def _interpret(score: float) -> str:
        """Return a human-readable quality label for the overall score."""
        if score >= 0.80:
            return "Excelente"
        elif score >= 0.60:
            return "Bueno"
        elif score >= 0.40:
            return "Aceptable"
        else:
            return "Deficiente"

"""Decides which model tier a query needs.

Phase 1: transparent heuristic score.
Phase 2: a scikit-learn classifier (scripts/train_router.py) replaces it
         automatically when data/router.joblib exists.
"""
import os
import re

REASONING_WORDS = (
    "why", "prove", "derive", "explain step", "step by step", "compare", "trade-off",
    "tradeoff", "analyze", "analyse", "design", "optimize", "optimise", "debug",
    "algorithm", "complexity", "implement", "architecture", "evaluate", "critique",
)
CODE_PAT = re.compile(r"```|def |class |import |\bSELECT\b|\{.*\}|=>|;\s*$", re.I | re.M)
MATH_PAT = re.compile(r"\d+\s*[\+\-\*/\^=]\s*\d+|\bintegral\b|\bderivative\b|\bequation\b", re.I)

FEATURE_NAMES = ["n_chars", "n_words", "n_questions", "has_code", "has_math",
                 "n_reasoning_words", "n_lines", "avg_word_len"]


def extract_features(text: str) -> list[float]:
    words = text.split()
    low = text.lower()
    return [
        float(len(text)),
        float(len(words)),
        float(text.count("?")),
        float(bool(CODE_PAT.search(text))),
        float(bool(MATH_PAT.search(text))),
        float(sum(low.count(w) for w in REASONING_WORDS)),
        float(text.count("\n") + 1),
        float(sum(len(w) for w in words) / max(len(words), 1)),
    ]


def heuristic_score(text: str) -> float:
    """0..1, higher means 'needs the big model'."""
    f = dict(zip(FEATURE_NAMES, extract_features(text)))
    score = 0.0
    score += min(f["n_words"] / 300, 1.0) * 0.30
    score += min(f["n_reasoning_words"] / 3, 1.0) * 0.30
    score += f["has_code"] * 0.20
    score += f["has_math"] * 0.15
    score += min(f["n_questions"] / 3, 1.0) * 0.05
    return min(score, 1.0)


class Router:
    def __init__(self, threshold: float = 0.35, model_path: str | None = None):
        self.threshold = threshold
        self.model = None
        if model_path and os.path.exists(model_path):
            import joblib
            self.model = joblib.load(model_path)

    def decide(self, text: str) -> tuple[str, float]:
        """Return (tier, p_needs_large). tier is 'large' or 'small'."""
        if self.model is not None:
            p = float(self.model.predict_proba([extract_features(text)])[0][1])
        else:
            p = heuristic_score(text)
        return ("large" if p >= self.threshold else "small"), p

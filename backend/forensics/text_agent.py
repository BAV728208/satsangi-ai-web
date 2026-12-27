from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

from backend.forensics.trained_heads import TrainedHeadManager
from backend.forensics.utils import clamp, safe_json_load

AI_TRANSITION_PHRASES = (
    "in conclusion",
    "furthermore",
    "moreover",
    "additionally",
    "it is important to note",
    "it is worth noting",
    "delve into",
    "tapestry",
    "testament to",
    "comprehensive overview",
    "in summary",
    "on the other hand",
    "plays a crucial role",
    "in today's fast-paced",
    "landscape of",
    "underscore the importance",
)

TEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["AI", "Human", "Uncertain"]},
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        "reasoning": {"type": "string"},
        "signals": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "confidence", "reasoning", "signals"],
}


def compute_text_features(text: str) -> Dict[str, float]:
    """Extract stylometric, burstiness, and transition-density features from text."""
    clean = re.sub(r"\s+", " ", text).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if not sentences and clean:
        sentences = [clean]
    words = re.findall(r"\b[\w’'-]+\b", clean.lower(), flags=re.UNICODE)
    if not words:
        return {
            "word_count": 0.0,
            "sentence_count": 0.0,
            "type_token_ratio": 0.0,
            "repetition_ratio": 0.0,
            "avg_sentence_words": 0.0,
            "sentence_length_std": 0.0,
            "burstiness": 0.0,
            "punct_entropy": 0.0,
            "ai_phrase_density": 0.0,
            "contraction_ratio": 0.0,
        }

    unique = len(set(words))
    ttr = unique / len(words)
    bigrams = list(zip(words, words[1:]))
    repeat = 1.0 - (len(set(bigrams)) / max(1, len(bigrams)))

    sent_lengths = [len(re.findall(r"\b[\w’'-]+\b", s, flags=re.UNICODE)) for s in sentences]
    avg_len = sum(sent_lengths) / max(1, len(sent_lengths))
    variance = sum((l - avg_len) ** 2 for l in sent_lengths) / max(1, len(sent_lengths))
    std_len = math.sqrt(variance)
    # Burstiness: coefficient of variation of sentence lengths (humans vary more).
    burstiness = std_len / max(1.0, avg_len)

    puncts = re.findall(r"[.,!?;:—–\-()\"']", text)
    if puncts:
        counts = Counter(puncts)
        total_p = len(puncts)
        punct_entropy = -sum((c / total_p) * math.log2(c / total_p) for c in counts.values())
    else:
        punct_entropy = 0.0

    lowered = clean.lower()
    phrase_hits = sum(lowered.count(p) for p in AI_TRANSITION_PHRASES)
    ai_phrase_density = (phrase_hits * 100.0) / max(1, len(words))

    contractions = len(re.findall(r"\b\w+['’](?:t|s|re|ve|ll|d|m)\b", lowered))
    contraction_ratio = contractions / max(1, len(words))

    return {
        "word_count": float(len(words)),
        "sentence_count": float(len(sentences)),
        "type_token_ratio": round(ttr, 4),
        "repetition_ratio": round(repeat, 4),
        "avg_sentence_words": round(avg_len, 2),
        "sentence_length_std": round(std_len, 2),
        "burstiness": round(burstiness, 4),
        "punct_entropy": round(punct_entropy, 3),
        "ai_phrase_density": round(ai_phrase_density, 3),
        "contraction_ratio": round(contraction_ratio, 4),
    }


def score_sentences(text: str) -> List[Dict[str, Any]]:
    """Score individual sentences for AI-style uniformity and phrase markers."""
    clean = re.sub(r"\s+", " ", text).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if not sentences and clean:
        sentences = [clean]

    lengths = [len(re.findall(r"\b[\w’'-]+\b", s)) for s in sentences]
    mean_len = sum(lengths) / max(1, len(lengths))

    scored: List[Dict[str, Any]] = []
    for sent, w_len in zip(sentences[:80], lengths[:80]):
        low = sent.lower()
        phrase_hits = sum(1 for p in AI_TRANSITION_PHRASES if p in low)
        uniformity_bonus = 14.0 if (12 <= w_len <= 28 and abs(w_len - mean_len) <= 4.0) else 0.0
        has_contraction = bool(re.search(r"\b\w+['’](?:t|s|re|ve|ll|d|m)\b", low))
        raw = 42.0 + uniformity_bonus + (phrase_hits * 22.0) - (10.0 if has_contraction else 0.0)
        if w_len < 6:
            raw -= 10.0
        score = round(clamp(raw, 5.0, 95.0), 1)
        band = "high" if score >= 62 else ("low" if score <= 38 else "mid")
        scored.append({"text": sent, "ai_likelihood": score, "band": band, "words": w_len})
    return scored


def analyze_text(
    text: str,
    trained_heads: TrainedHeadManager,
    ollama_chat_fn: Optional[Callable[[str, Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    perplexity_fn: Optional[Callable[[str], Optional[float]]] = None,
) -> Dict[str, Any]:
    """Run multi-signal text forensics combining stylometry, perplexity, classifier, and Ollama."""
    if not text.strip():
        return {"status": "Error", "message": "Please enter some text first."}

    stylometry = compute_text_features(text)
    sentences = score_sentences(text)

    # Optional DistilGPT-2 / local LM perplexity
    perplexity = perplexity_fn(text) if perplexity_fn else None
    if perplexity is not None:
        stylometry["perplexity"] = round(perplexity, 2)

    # Calibrated baseline prior or custom-trained classifier
    head_res = trained_heads.predict_likelihood("text", stylometry)
    head_score = head_res["score"] if head_res["score"] is not None else 50.0

    # Perplexity adjustment (lower perplexity often correlates with smoother LLM output)
    ppl_score: Optional[float] = None
    if perplexity is not None:
        # Typical human prose on distilgpt2 tends > 55, fluent LLM prose < 35
        ppl_score = clamp(100.0 - ((perplexity - 15.0) * 1.45), 8.0, 92.0)

    # Optional Ollama structured agent
    agent = None
    agent_source = head_res["source"]
    if ollama_chat_fn is not None:
        prompt = (
            "Analyze the writing style for evidence consistent with AI-generated text. "
            "Do not claim certainty or authorship. Distinguish style evidence from proof. "
            "Return JSON matching the supplied schema. Consider repetitive phrasing, "
            "uniform sentence structure (low burstiness), generic transitions, unusually polished consistency, "
            "or natural human variation. Keep reasoning under 75 words and provide 2-4 concise signals.\n\n"
            f"TEXT:\n{text[:120000]}"
        )
        agent = ollama_chat_fn(prompt, TEXT_SCHEMA)
        if agent and agent.get("verdict") in {"AI", "Human", "Uncertain"}:
            agent_source = agent.get("_model_label", "Ollama text agent")
        else:
            agent = None

    # Conservative multi-signal fusion
    signals_weighted: List[tuple[float, float]] = [(head_score, 0.35 if agent else 0.70)]
    if ppl_score is not None:
        signals_weighted.append((ppl_score, 0.20 if agent else 0.30))
    if agent is not None:
        model_fake = {"AI": 92.0, "Human": 8.0, "Uncertain": 50.0}[agent["verdict"]]
        signals_weighted.append((model_fake, 0.55))

    total_w = sum(w for _, w in signals_weighted)
    fused_fake = sum(s * w for s, w in signals_weighted) / max(1e-6, total_w)

    if agent:
        raw_conf = float(agent.get("confidence", 55))
        confidence = clamp(raw_conf * 0.78 + 20.0 * abs(fused_fake - 50.0) / 50.0, 20.0, 88.0)
        evidence = list(agent.get("signals") or [])
        reasoning = agent.get("reasoning", "Language model and stylometry signals fused.")
    else:
        confidence = clamp(42.0 + 25.0 * abs(fused_fake - 50.0) / 50.0, 25.0, 74.0)
        evidence = [
            f"Sentence burstiness (length variance): {stylometry['burstiness']:.2f} "
            f"({'uniform' if stylometry['burstiness'] < 0.32 else 'varied'})",
            f"Vocabulary richness (TTR): {stylometry['type_token_ratio']:.2f}",
            f"AI transition phrase density: {stylometry['ai_phrase_density']:.2f} per 100 words",
            f"Bigram repetition ratio: {stylometry['repetition_ratio']:.2f}",
        ]
        if perplexity is not None:
            evidence.append(f"Language model perplexity: {perplexity:.1f}")
        reasoning = (
            "Combined stylometric burstiness, transition-phrase density, and calibrated forensic weights"
            + (" with local LM perplexity." if perplexity is not None else " (Ollama offline — style-only check).")
        )

    if stylometry["word_count"] < 25:
        confidence = min(confidence, 45.0)
        evidence.append("Short sample (<25 words): confidence reduced because short texts are inherently ambiguous.")

    verdict = (
        "Likely AI-generated"
        if fused_fake >= 62
        else ("Likely human-written" if fused_fake <= 38 else "Uncertain")
    )

    return {
        "type": "text",
        "verdict": verdict,
        "ai_likelihood": round(clamp(fused_fake), 1),
        "confidence": round(clamp(confidence), 1),
        "reasoning": reasoning,
        "evidence": evidence,
        "agent": agent_source if not agent else f"{agent_source} + {head_res['source']}",
        "stylometry": stylometry,
        "sentences": sentences,
    }

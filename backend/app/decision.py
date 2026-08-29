"""
Final decision = combine three independent votes (technical indicators, Groq,
pattern-ML) into one bias/confidence. Same philosophy as the original 2-way
merge: agreement between sources boosts confidence, a genuine UP-vs-DOWN
conflict forces NEUTRAL (don't trade) rather than picking a side arbitrarily.
A source sitting at NEUTRAL neither helps nor blocks the others -- it simply
doesn't vote.
"""
AGREEMENT_BONUS = {1: 0, 2: 8, 3: 15}


def merge_signals(tech_bias: str, tech_score: float, groq_result: dict,
                   pattern_bias: str, pattern_confidence: int) -> dict:
    tech_conf = int(min(100, abs(tech_score) * 100))
    g_bias = groq_result.get("overall_bias", "NEUTRAL")
    g_conf = int(groq_result.get("overall_confidence", 0))

    votes = [(tech_bias, tech_conf), (g_bias, g_conf), (pattern_bias, pattern_confidence)]
    directional = [(bias, conf) for bias, conf in votes if bias in ("UP", "DOWN")]
    ups = [v for v in directional if v[0] == "UP"]
    downs = [v for v in directional if v[0] == "DOWN"]

    if ups and downs:
        # Conflicting directional signals -- don't trade rather than guess.
        final_bias, final_confidence, agreement = "NEUTRAL", 0, False
    elif not directional:
        final_bias, final_confidence, agreement = "NEUTRAL", 0, False
    else:
        agreeing = ups or downs
        final_bias = agreeing[0][0]
        avg_conf = sum(c for _, c in agreeing) / len(agreeing)
        final_confidence = int(min(100, avg_conf + AGREEMENT_BONUS[len(agreeing)]))
        agreement = len(agreeing) > 1

    return {
        "final_bias": final_bias,
        "final_confidence": final_confidence,
        "technical_bias": tech_bias,
        "technical_confidence": tech_conf,
        "groq_bias": g_bias,
        "groq_confidence": g_conf,
        "pattern_bias": pattern_bias,
        "pattern_confidence": pattern_confidence,
        "agreement": agreement,
        "horizon_predictions": groq_result.get("horizon_predictions", []),
        "major_reasons": groq_result.get("major_reasons", []),
        "key_risks": groq_result.get("key_risks", []),
        "source": groq_result.get("source", "unknown"),
    }

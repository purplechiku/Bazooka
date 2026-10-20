"""
Hinglish (Hindi-English Code-Mixed) Sentiment Normalizer.

Enables the classical ML sentiment analyzer to accurately understand
Hinglish reviews by standardizing colloquial Hindi expressions into their
sentiment-bearing English equivalents before TF-IDF vectorization.
"""

import re

# Dictionary mapping common Hinglish sentiment expressions to English equivalents
# that exist in the IMDB training vocabulary.
HINGLISH_MAP = {
    # Strong Negative Expressions
    r"\bbakwas\b": "terrible",
    r"\bbakwaas\b": "terrible",
    r"\bbekar\b": "awful",
    r"\bbekaar\b": "awful",
    r"\bghatiya\b": "horrible",
    r"\bfaltu\b": "wasteful",
    r"\bfaaltu\b": "wasteful",
    r"\bbore\b": "boring",
    r"\bboring\b": "boring",
    r"\bbakchod\b": "nonsense",
    r"\bkooda\b": "garbage",
    r"\bgandagi\b": "disgusting",
    r"\btime waste\b": "waste of time",
    r"\btime-waste\b": "waste of time",
    r"\bmat dekhna\b": "do not watch",
    r"\bmat dekho\b": "do not watch",
    r"\bmat jao\b": "do not go",
    r"\bbilkul bekar\b": "totally awful",
    r"\bbilkul bakwas\b": "completely terrible",
    r"\bburi\b": "bad",
    r"\bbura\b": "bad",
    r"\bsir dard\b": "headache awful",
    r"\bsirdard\b": "headache awful",
    r"\bpaise barbad\b": "waste of money",
    r"\bpaisa barbad\b": "waste of money",

    # Strong Positive Expressions
    r"\bmast\b": "fantastic",
    r"\bmaast\b": "fantastic",
    r"\bzabardast\b": "outstanding",
    r"\bzabardust\b": "outstanding",
    r"\bshandar\b": "splendid",
    r"\bshaandaar\b": "magnificent",
    r"\blallantop\b": "superb",
    r"\bhitt\b": "hit",
    r"\bpaisa wasool\b": "worth watching excellent",
    r"\bpaisawasool\b": "worth watching excellent",
    r"\bkamal\b": "amazing",
    r"\bkamaal\b": "amazing",
    r"\bgajab\b": "incredible",
    r"\bgazab\b": "incredible",
    r"\bfaad\b": "phenomenal",
    r"\bfaadu\b": "phenomenal",
    r"\bbawal\b": "sensational",
    r"\bchha gaya\b": "triumphant great",
    r"\bmazza aa gaya\b": "thoroughly enjoyed great",
    r"\bmaza aa gaya\b": "thoroughly enjoyed great",
    r"\bmazedaar\b": "delightful",
    r"\bmazedar\b": "delightful",
    r"\baccha\b": "good",
    r"\bacchi\b": "good",
    r"\bacha\b": "good",
    r"\bachi\b": "good",
    r"\bachha\b": "good",
    r"\bachhi\b": "good",
    r"\bbohot accha\b": "very good",
    r"\bbahut acchi\b": "very good",
    r"\bbahut achi\b": "very good",
    r"\bbest hai\b": "is the best",

    # Neutral / Contextual Connectors
    r"\bhaaye\b": "",
    r"\byaar\b": "",
    r"\bbhai\b": "",
    r"\blekin\b": "but",
    r"\bpar\b": "but",
    r"\bkyunki\b": "because",
    r"\bkyuki\b": "because",
    r"\baur\b": "and",
    r"\bfilm me\b": "in the movie",
    r"\bacting me\b": "in acting",
}


def detect_hinglish(text: str) -> bool:
    """
    Detects if the input text contains characteristic Hinglish slang or sentiment tokens.
    """
    if not isinstance(text, str):
        return False
    lower = text.lower()
    for pattern in HINGLISH_MAP.keys():
        if re.search(pattern, lower):
            return True
    return False


def normalize_hinglish(text: str) -> tuple[str, bool]:
    """
    Translates colloquial Hinglish sentiment tokens into English equivalents.

    Returns
    -------
    tuple[str, bool]
        (normalized_text, was_hinglish_detected)
    """
    if not isinstance(text, str):
        return text, False

    is_hinglish = False
    processed = text.lower()

    for pattern, replacement in HINGLISH_MAP.items():
        if re.search(pattern, processed):
            is_hinglish = True
            processed = re.sub(pattern, replacement, processed)

    return processed, is_hinglish


if __name__ == "__main__":
    tests = [
        "Bhai movie bilkul bakwas thi, total time waste!",
        "Acting bahut mast thi aur story bhi zabardast!",
        "Paisa wasool film hai, theater me zaroor dekho."
    ]
    for t in tests:
        norm, detected = normalize_hinglish(t)
        print(f"Original  : {t}")
        print(f"Normalized: {norm} (Detected: {detected})\n")

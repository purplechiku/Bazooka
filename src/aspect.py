"""
Aspect-Based Sentiment Analysis (ABSA) Engine.

Extracts specific domain aspects (e.g., Acting, Direction, Plot, Music,
or Battery, Camera, Performance) from a review, splits the review into
contextual clauses, and calculates targeted sentiment scores per aspect.
"""

import re
from typing import Dict, List, Any

# Domain Aspect Lexicons
ASPECT_TAXONOMY = {
    "movie": {
        "Acting & Performance": ["acting", "actor", "actress", "cast", "performance", "performances", "character", "role"],
        "Story & Plot": ["plot", "story", "script", "screenplay", "ending", "twist", "climax", "writing"],
        "Direction": ["direction", "director", "directing", "filmmaking", "filmmaker", "vision"],
        "Cinematography & Visuals": ["cinematography", "visual", "visuals", "camera", "cgi", "effects", "shot", "shots", "vfx"],
        "Music & Score": ["music", "song", "songs", "soundtrack", "score", "sound", "bgm", "audio"],
        "Pacing & Length": ["pacing", "pace", "length", "duration", "runtime", "slow", "drag", "boring", "fast"]
    },
    "tech_product": {
        "Battery & Charging": ["battery", "charge", "charging", "backup", "drain", "mah"],
        "Camera & Photos": ["camera", "photo", "picture", "sensor", "lens", "video", "night mode", "portrait"],
        "Performance & Speed": ["performance", "speed", "fast", "processor", "chipset", "lag", "ram", "gaming", "smooth"],
        "Display & Screen": ["display", "screen", "oled", "amoled", "refresh rate", "brightness", "hz"],
        "Build & Design": ["build", "design", "look", "weight", "premium", "plastic", "glass", "durability", "feel"],
        "Price & Value": ["price", "cost", "value", "money", "expensive", "cheap", "budget", "worth", "affordable"]
    }
}


def split_into_clauses(text: str) -> List[str]:
    """
    Splits a complex sentence into smaller clauses based on contrastive
    conjunctions (but, however, yet, etc.) and punctuation.
    """
    if not isinstance(text, str):
        return []

    # Standardize whitespace
    text = " ".join(text.split())

    # Split delimiters: period, exclamation, question mark, semicolon, or conjunctions
    clause_delimiters = r"(?:(?<=[.!?])\s+|[;,]|\s+\b(?:but|however|although|though|whereas|while|yet|except)\b\s+)"
    raw_clauses = re.split(clause_delimiters, text, flags=re.IGNORECASE)

    # Filter out empty or whitespace-only clauses
    clauses = [c.strip() for c in raw_clauses if len(c.strip()) > 3]
    return clauses if clauses else [text]


def extract_aspect_sentiment(text: str, domain: str = "movie", predict_fn = None) -> List[Dict[str, Any]]:
    """
    Performs aspect-based sentiment extraction on the input review.

    Parameters
    ----------
    text : str
        Review text.
    domain : str
        'movie' or 'tech_product'.
    predict_fn : callable
        Function returning (sentiment_label, confidence_score).

    Returns
    -------
    List[Dict[str, Any]]
        List of aspects detected with sentiment, confidence, and context clause.
    """
    aspect_dict = ASPECT_TAXONOMY.get(domain, ASPECT_TAXONOMY["movie"])
    clauses = split_into_clauses(text)

    aspect_results = []

    for aspect_name, keywords in aspect_dict.items():
        matched_clauses = []
        for clause in clauses:
            lower_clause = clause.lower()
            if any(re.search(rf"\b{kw}\b", lower_clause) for kw in keywords):
                matched_clauses.append(clause)

        if matched_clauses:
            combined_context = " ".join(matched_clauses)
            
            # Use provided prediction function or fallback
            if predict_fn is not None:
                sentiment, confidence = predict_fn(combined_context)
            else:
                sentiment, confidence = "Neutral", 0.50

            aspect_results.append({
                "aspect": aspect_name,
                "sentiment": sentiment,
                "confidence": confidence,
                "context": combined_context
            })

    return aspect_results


if __name__ == "__main__":
    sample = "The acting was phenomenal and cinematography was stunning, but the plot was terrible and pacing was so slow."
    print("Clauses:")
    for cl in split_into_clauses(sample):
        print(f" - {cl}")

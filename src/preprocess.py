"""
Text Preprocessing Module for Sentiment Analysis.

This module provides functions to clean and preprocess raw text data for NLP tasks.
It follows classic NLP pipeline steps:
1. Lowercasing
2. HTML tag removal
3. URL removal
4. Punctuation and digit removal
5. Stopword filtering (with negations preserved for sentiment context)
6. Word lemmatization using WordNet
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Efficiently check and download required NLTK datasets only if missing
REQUIRED_NLTK_PACKAGES = [
    ('corpora/stopwords', 'stopwords'),
    ('corpora/wordnet', 'wordnet'),
    ('corpora/omw-1.4', 'omw-1.4'),
    ('tokenizers/punkt', 'punkt'),
    ('tokenizers/punkt_tab', 'punkt_tab')
]
for res_path, pkg in REQUIRED_NLTK_PACKAGES:
    try:
        nltk.data.find(res_path)
    except LookupError:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

# Initialize WordNet lemmatizer
lemmatizer = WordNetLemmatizer()

# Define negations to keep so sentiment is preserved
# Words like "not", "no", "never" drastically invert meaning (e.g., "not good" vs "good")
NEGATION_WORDS = {'not', 'no', 'nor', 'never'}

try:
    standard_stopwords = set(stopwords.words('english'))
    # Retain negations by excluding them from the stopword set
    CUSTOM_STOPWORDS = standard_stopwords - NEGATION_WORDS
except Exception:
    # Safe fallback if offline
    CUSTOM_STOPWORDS = set()


def clean_text(text: str) -> str:
    """
    Cleans raw review text for classical machine learning sentiment classification.

    Parameters
    ----------
    text : str
        Raw input string (e.g., movie review).

    Returns
    -------
    str
        Preprocessed, normalized, and lemmatized string.
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Expand common negative contractions before stripping punctuation
    # e.g., "don't" -> "do not", "wasn't" -> "was not"
    text = re.sub(r"n['’]t\b", " not", text)
    text = re.sub(r"can['’]t\b", "can not", text)
    text = re.sub(r"won['’]t\b", "will not", text)

    # 3. Strip HTML tags (e.g., <br />, <p>, </div>)
    text = re.sub(r"<[^>]+>", " ", text)

    # 4. Strip URLs (e.g., http://... or www....)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # 5. Strip numbers and punctuation (preserve only alphabetical letters and spaces)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # 6. Tokenize by whitespace
    tokens = text.split()

    # 7. Remove stopwords (except negations) and lemmatize
    cleaned_tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in CUSTOM_STOPWORDS and len(token) > 1
    ]

    return " ".join(cleaned_tokens)


if __name__ == "__main__":
    # Quick sanity test
    sample_text = "This movie wasn't good at all! <br /> I hated 100% of it. Visit https://example.com"
    print("Original:", sample_text)
    print("Cleaned :", clean_text(sample_text))

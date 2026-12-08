
import os
import re
import html
from functools import lru_cache
import nltk

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.tokenize import TreebankWordTokenizer
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet


# --------------------------------------------------
# NLTK DATA SETUP (SERVERLESS-SAFE)
# --------------------------------------------------

NLTK_TMP_DIR = "/tmp/nltk_data"


@lru_cache(maxsize=1)
def ensure_nltk_resources() -> bool:
    """
    Ensure required NLTK corpora/taggers are available.
    Downloads into /tmp/nltk_data on read-only serverless filesystems.
    """
    if NLTK_TMP_DIR not in nltk.data.path:
        nltk.data.path.append(NLTK_TMP_DIR)

    required = [
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]

    all_ready = True
    for resource_path, package_name in required:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                os.makedirs(NLTK_TMP_DIR, exist_ok=True)
                nltk.download(package_name, download_dir=NLTK_TMP_DIR, quiet=True)
            except Exception:
                all_ready = False

    return all_ready


# --------------------------------------------------
# INITIALIZATION
# --------------------------------------------------

tokenizer = TreebankWordTokenizer()
lemmatizer = WordNetLemmatizer()

NEGATION_WORDS = {"no", "not", "nor", "never"}

STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text: str) -> str:

    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# TOPIC MODELING STOPWORDS
# --------------------------------------------------

TOPIC_STOP_WORDS = STOP_WORDS.union({
    "film", "films",
    "movie", "movies",
    "cinema",
    "does", "did",
    "n't", "'re", "'ve", "'ll", "'d", "'s",
    "really", "just", "like",
    "no", "not", "nor", "never"
})


# --------------------------------------------------
# POS TAGGING AND LEMMATIZATION
# --------------------------------------------------

def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return wordnet.ADJ

    elif tag.startswith("V"):
        return wordnet.VERB

    elif tag.startswith("N"):
        return wordnet.NOUN

    elif tag.startswith("R"):
        return wordnet.ADV

    return wordnet.NOUN


def lemmatize_tokens(tokens: list) -> list:
    if not tokens:
        return []

    ensure_nltk_resources()

    try:
        tagged_tokens = nltk.pos_tag(tokens)

        lemmatized_tokens = [
            lemmatizer.lemmatize(word, get_wordnet_pos(tag))
            for word, tag in tagged_tokens
        ]

        return lemmatized_tokens
    except LookupError:
        return tokens


# --------------------------------------------------
# TOPIC MODELING PREPROCESSING
# --------------------------------------------------

def preprocess_for_topics(text: str) -> list:

    cleaned_text = clean_text(text)

    tokens = tokenizer.tokenize(cleaned_text)

    processed_tokens = []

    for word in tokens:

        # Remove contraction fragments
        if word.startswith("'"):
            continue

        # Remove topic-specific stopwords
        if word in TOPIC_STOP_WORDS:
            continue

        # Remove short words
        if len(word) <= 2:
            continue

        processed_tokens.append(word)

    # Apply POS-aware lemmatization
    processed_tokens = lemmatize_tokens(processed_tokens)

    # Remove stopwords again after lemmatization
    processed_tokens = [
        word for word in processed_tokens
        if word not in TOPIC_STOP_WORDS and len(word) > 2
    ]

    return processed_tokens


# --------------------------------------------------
# PREPROCESS MULTIPLE REVIEWS FOR TOPIC MODELING
# --------------------------------------------------

def preprocess_reviews_for_topics(reviews: list) -> list:

    processed_reviews = []

    for review in reviews:

        if isinstance(review, dict):

            original_text = (
                review.get("review_text")
                or review.get("content")
                or ""
            )

        else:
            original_text = review

        tokens = preprocess_for_topics(original_text)

        processed_reviews.append({
            "original_review": original_text,
            "processed_tokens": tokens,
            "processed_text": " ".join(tokens)
        })

    return processed_reviews


# --------------------------------------------------
# GENERAL TEXT PREPROCESSING
# Used separately for sentiment-related tasks
# --------------------------------------------------

def preprocess_text(text: str) -> list:

    cleaned_text = clean_text(text)

    tokens = tokenizer.tokenize(cleaned_text)

    return [
        word for word in tokens
        if word not in STOP_WORDS
        and (len(word) > 2 or word in NEGATION_WORDS)
    ]


# --------------------------------------------------
# PREPROCESS MULTIPLE REVIEWS
# --------------------------------------------------

def preprocess_reviews(reviews: list) -> list:

    processed_reviews = []

    for review in reviews:

        if isinstance(review, dict):

            original_text = review.get("review_text", "")

            metadata = {
                key: value
                for key, value in review.items()
                if key != "review_text"
            }

        else:

            original_text = review
            metadata = {}

        tokens = preprocess_text(original_text)

        processed_reviews.append({
            "original_review": original_text,
            "processed_tokens": tokens,
            "processed_text": " ".join(tokens),
            "metadata": metadata
        })

    return processed_reviews

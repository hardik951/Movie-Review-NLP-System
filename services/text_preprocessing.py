
import re
import html

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.tokenize import TreebankWordTokenizer

tokenizer = TreebankWordTokenizer()

NEGATION_WORDS = {"no", "not", "nor", "never"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS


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


# Words that do not contribute useful movie-topic information
TOPIC_STOP_WORDS = STOP_WORDS.union({
    "film", "films",
    "movie", "movies",
    "cinema",
    "does", "did",
    "n't", "'re", "'ve", "'ll", "'d", "'s",
    "really", "just", "like",
    "no", "not", "nor", "never"
})


def preprocess_for_topics(text: str) -> list:
    cleaned_text = clean_text(text)
    tokens = tokenizer.tokenize(cleaned_text)

    processed_tokens = []

    for word in tokens:
        # Remove contraction fragments
        if word.startswith("'"):
            continue

        if word in TOPIC_STOP_WORDS:
            continue

        if len(word) <= 2:
            continue

        processed_tokens.append(word)

    return processed_tokens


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

def preprocess_text(text: str) -> list:
    cleaned_text = clean_text(text)
    tokens = tokenizer.tokenize(cleaned_text)

    return [
        word for word in tokens
        if word not in STOP_WORDS
        and (len(word) > 2 or word in NEGATION_WORDS)
    ]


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

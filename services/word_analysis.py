
from collections import Counter


def get_word_frequencies(processed_reviews: list, top_n: int = 20):
    all_words = []

    for review in processed_reviews:
        all_words.extend(review["processed_tokens"])

    word_counts = Counter(all_words)

    return [
        {"word": word, "frequency": count}
        for word, count in word_counts.most_common(top_n)
    ]

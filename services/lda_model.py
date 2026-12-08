
from gensim import corpora
from gensim.models import LdaModel


def train_lda(processed_reviews, num_topics=3, passes=10):

    documents = [
        review["processed_tokens"]
        for review in processed_reviews
        if review["processed_tokens"]
    ]

    if len(documents) < num_topics:
        raise ValueError(
            f"At least {num_topics} non-empty reviews are required."
        )

    dictionary = corpora.Dictionary(documents)

    # Adaptive vocabulary filtering for small and large datasets
    if len(documents) < 100:
        no_below = 2
        no_above = 0.8
    else:
        no_below = 5
        no_above = 0.5

    dictionary.filter_extremes(
        no_below=no_below,
        no_above=no_above
    )

    if len(dictionary) == 0:
        raise ValueError(
            "Vocabulary is empty after filtering. "
            "Try relaxing the vocabulary filtering thresholds."
        )

    corpus = [
        dictionary.doc2bow(document)
        for document in documents
    ]

    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=42,
        passes=passes,
        alpha="auto",
        per_word_topics=True
    )

    return lda_model, corpus, dictionary

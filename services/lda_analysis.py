
from gensim.models import CoherenceModel

from services.text_preprocessing import preprocess_reviews_for_topics
from services.word_analysis import get_word_frequencies
from services.lda_model import train_lda


def analyze_reviews_with_lda(
    reviews,
    num_topics=3,
    passes=10,
    top_n_words=10
):
    # Extract review text from the input records
    review_texts = []

    for review in reviews:
        if isinstance(review, dict):
            text = (
                review.get("content")
                or review.get("review_text")
                or ""
            )
        else:
            text = review

        review_texts.append(text)

    # Preprocess reviews
    processed_reviews = preprocess_reviews_for_topics(review_texts)

    valid_reviews = []
    valid_processed_reviews = []

    for original, processed in zip(reviews, processed_reviews):
        if processed["processed_tokens"]:
            valid_reviews.append(original)
            valid_processed_reviews.append(processed)

    if len(valid_processed_reviews) < num_topics:
        raise ValueError(
            f"At least {num_topics} non-empty reviews are required."
        )

    # Word frequency analysis
    word_frequencies = get_word_frequencies(
        valid_processed_reviews,
        top_n=20
    )

    # Train LDA
    lda_model, corpus, dictionary = train_lda(
        valid_processed_reviews,
        num_topics=num_topics,
        passes=passes
    )

    # Extract discovered topics
    topics = []

    for topic_id in range(num_topics):
        topic_words = lda_model.show_topic(
            topic_id,
            topn=top_n_words
        )

        topics.append({
            "topic_id": topic_id + 1,
            "words": [
                {
                    "word": word,
                    "probability": round(float(probability) * 100, 2)
                }
                for word, probability in topic_words
            ]
        })

    # Document-topic distributions
    document_topics = []

    for index, bow in enumerate(corpus):
        topic_distribution = lda_model.get_document_topics(
            bow,
            minimum_probability=0
        )

        review_topics = [
            {
                "topic_id": topic_id + 1,
                "probability": round(float(probability) * 100, 2)
            }
            for topic_id, probability in topic_distribution
        ]

        original = valid_reviews[index]

        document_topics.append({
            "review_number": index + 1,
            "original_review": (
                original.get("content")
                or original.get("review_text")
                if isinstance(original, dict)
                else original
            ),
            "processed_text": valid_processed_reviews[index]["processed_text"],
            "sentiment": (
                original.get("sentiment")
                if isinstance(original, dict)
                else None
            ),
            "topics": review_topics
        })

    # Evaluate topic coherence
    coherence_model = CoherenceModel(
        model=lda_model,
        texts=[
            review["processed_tokens"]
            for review in valid_processed_reviews
        ],
        dictionary=dictionary,
        coherence="c_v"
    )

    coherence_score = coherence_model.get_coherence()

    return {
        "total_reviews_received": len(reviews),
        "total_reviews_analyzed": len(valid_reviews),
        "num_topics": num_topics,
        "vocabulary_size": len(dictionary),
        "word_frequencies": word_frequencies,
        "discovered_topics": topics,
        "coherence_score": round(coherence_score, 4),
        "document_topic_distribution": document_topics
    }

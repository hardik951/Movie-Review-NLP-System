
import os
from functools import lru_cache

from gensim.models import CoherenceModel
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from services.text_preprocessing import preprocess_reviews_for_topics
from services.word_analysis import get_word_frequencies
from services.lda_model import train_lda


# --------------------------------------------------
# SEMANTIC TOPIC NAMING
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SIMILARITY_THRESHOLD = 0.28
MAX_REASSIGNMENT_GAP = 0.08
TFIDF_SIMILARITY_THRESHOLD = 0.05
TFIDF_MAX_REASSIGNMENT_GAP = 0.05

REPRESENTATIVE_REVIEW_COUNT = 3
MAX_REVIEW_CHARS = 300

TOPIC_CATEGORIES = {
    "Action and Adventure": (
        "action sequences, fights, stunts, adventure, "
        "chases, battles and exciting events"
    ),
    "Crime and Mystery": (
        "crime, criminals, detectives, investigations, "
        "mysteries, murder and corruption"
    ),
    "Suspense and Thriller": (
        "suspense, tension, psychological twists, "
        "uncertainty, danger and unexpected revelations"
    ),
    "Family and Relationships": (
        "family bonds, parents, children, relationships, "
        "friendship and emotional connections"
    ),
    "Romance and Love": (
        "romantic relationships, love, attraction, "
        "marriage and emotional intimacy"
    ),
    "Comedy and Humor": (
        "comedy, jokes, funny situations, humor, "
        "laughter and entertaining moments"
    ),
    "Horror and Fear": (
        "horror, fear, ghosts, monsters, supernatural events "
        "and frightening experiences"
    ),
    "Science Fiction and Space": (
        "space exploration, science, technology, aliens, "
        "time travel, planets and futuristic worlds"
    ),
    "Fantasy and Imagination": (
        "fantasy, magic, mythical creatures, imaginary worlds "
        "and supernatural powers"
    ),
    "Drama and Emotions": (
        "emotional struggles, personal conflicts, suffering, "
        "life experiences and dramatic events"
    ),
    "Character Development": (
        "characters, personalities, character growth, "
        "motivations, decisions and personal transformation"
    ),
    "Story and Screenplay": (
        "storytelling, plot, screenplay, narrative structure, "
        "story progression and plot twists"
    ),
    "Acting and Performances": (
        "acting, actors, performances, dialogue delivery, "
        "cast, character portrayal and expressions"
    ),
    "Direction and Filmmaking": (
        "director, filmmaking, creative direction, "
        "cinematic storytelling and production"
    ),
    "Visuals and Cinematography": (
        "cinematography, visuals, camera work, visual effects, "
        "scenery, editing and soundtrack"
    ),
    "Social and Political Themes": (
        "society, politics, social issues, inequality, "
        "justice, discrimination and human rights"
    ),
    "War and History": (
        "historical events, wars, soldiers, military conflicts, "
        "historical figures and political history"
    ),
    "Humanity and Society": (
        "human nature, mankind, society, moral questions, "
        "human behavior and philosophical ideas"
    ),
    "General Audience Discussion": (
        "general opinions, personal reactions, reviews "
        "and miscellaneous audience discussions"
    )
}


@lru_cache(maxsize=1)
def get_topic_naming_resources():
    """
    Load Sentence Transformer once when available (non-serverless),
    otherwise return None to fall back to lightweight TF-IDF similarity.
    """
    labels = list(TOPIC_CATEGORIES.keys())
    descriptions = list(TOPIC_CATEGORIES.values())

    if os.getenv("VERCEL"):
        return None, None, labels, descriptions, None

    try:
        from sentence_transformers import SentenceTransformer, util

        model = SentenceTransformer(MODEL_NAME)
        category_embeddings = model.encode(
            descriptions,
            convert_to_tensor=True,
            normalize_embeddings=True
        )
        return model, util, labels, descriptions, category_embeddings
    except Exception:
        return None, None, labels, descriptions, None


def get_review_text(review):
    """
    Extract original review text from a review object.
    """
    if isinstance(review, dict):
        return (
            review.get("content")
            or review.get("review_text")
            or ""
        )

    return review if isinstance(review, str) else ""


def get_representative_reviews(
    topic_id,
    corpus,
    lda_model,
    valid_reviews
):
    """
    Select the most representative reviews for an LDA topic
    using their document-topic probabilities.
    """

    topic_reviews = []

    for index, bow in enumerate(corpus):

        distribution = dict(
            lda_model.get_document_topics(
                bow,
                minimum_probability=0
            )
        )

        topic_probability = float(
            distribution.get(topic_id, 0)
        )

        review_text = get_review_text(valid_reviews[index])

        if review_text.strip():
            topic_reviews.append(
                (topic_probability, review_text)
            )

    # Highest topic probability first.
    topic_reviews.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected_reviews = []

    for probability, review_text in topic_reviews[
        :REPRESENTATIVE_REVIEW_COUNT
    ]:

        selected_reviews.append(
            review_text[:MAX_REVIEW_CHARS]
        )

    return selected_reviews


def generate_topic_names(
    topic_word_lists,
    corpus,
    lda_model,
    valid_reviews
):
    """
    Generate semantic topic names using:
    1. LDA topic keywords.
    2. Representative movie reviews.
    3. Sentence Transformer embeddings.
    4. Global category assignment.
    """

    model, st_util, labels, descriptions, category_embeddings = (
        get_topic_naming_resources()
    )

    topic_descriptions = []

    # Construct semantic descriptions for every topic.
    for topic_id, topic_words in enumerate(topic_word_lists):

        keywords = [
            word for word, _ in topic_words
        ]

        representative_reviews = get_representative_reviews(
            topic_id,
            corpus,
            lda_model,
            valid_reviews
        )

        review_context = " ".join(
            representative_reviews
        )

        description = (
            "Movie review topic keywords: "
            + ", ".join(keywords)
            + ". Representative movie review content: "
            + review_context
        )

        topic_descriptions.append(description)

    if model is not None and category_embeddings is not None:
        # Encode all topic descriptions together.
        topic_embeddings = model.encode(
            topic_descriptions,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        # Calculate topic-to-category similarity.
        similarity_matrix = st_util.cos_sim(
            topic_embeddings,
            category_embeddings
        ).cpu().numpy()

        similarity_threshold = SIMILARITY_THRESHOLD
        max_reassignment_gap = MAX_REASSIGNMENT_GAP
    else:
        # Lightweight TF-IDF fallback for serverless environments (e.g., Vercel).
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )
        all_texts = descriptions + topic_descriptions
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        category_vectors = tfidf_matrix[:len(descriptions)]
        topic_vectors = tfidf_matrix[len(descriptions):]
        similarity_matrix = cosine_similarity(
            topic_vectors,
            category_vectors
        )

        similarity_threshold = TFIDF_SIMILARITY_THRESHOLD
        max_reassignment_gap = TFIDF_MAX_REASSIGNMENT_GAP

    # Find the globally optimal one-to-one assignment.
    topic_indices, category_indices = linear_sum_assignment(
        -similarity_matrix
    )

    assigned_categories = {
        topic_index: category_index
        for topic_index, category_index
        in zip(topic_indices, category_indices)
    }

    results = []

    for topic_index in range(len(topic_word_lists)):

        similarities = similarity_matrix[topic_index]

        # Individually best matching category.
        best_index = int(similarities.argmax())
        best_score = float(similarities[best_index])

        # Globally assigned category.
        assigned_index = assigned_categories.get(
            topic_index,
            best_index
        )

        assigned_score = float(
            similarities[assigned_index]
        )

        # Accept a different category only when its
        # semantic similarity remains reasonably close.
        if (
            assigned_score >= similarity_threshold
            and best_score - assigned_score
            <= max_reassignment_gap
        ):
            selected_index = assigned_index
            selected_score = assigned_score

        else:
            selected_index = best_index
            selected_score = best_score

        if selected_score < similarity_threshold:
            topic_name = "Unclassified Theme"
        else:
            topic_name = labels[selected_index]

        results.append({
            "topic_name": topic_name,
            "similarity_score": round(
                selected_score,
                4
            )
        })

    return results


# --------------------------------------------------
# LDA REVIEW ANALYSIS
# --------------------------------------------------

def analyze_reviews_with_lda(
    reviews,
    num_topics=3,
    passes=10,
    top_n_words=10
):

    # Extract review text.
    review_texts = [
        get_review_text(review)
        for review in reviews
    ]

    # Preprocess reviews.
    processed_reviews = preprocess_reviews_for_topics(
        review_texts
    )

    valid_reviews = []
    valid_processed_reviews = []

    for original, processed in zip(
        reviews,
        processed_reviews
    ):

        if processed["processed_tokens"]:
            valid_reviews.append(original)
            valid_processed_reviews.append(processed)

    if len(valid_processed_reviews) < num_topics:
        raise ValueError(
            f"At least {num_topics} non-empty reviews are required."
        )

    # Word frequency analysis.
    word_frequencies = get_word_frequencies(
        valid_processed_reviews,
        top_n=20
    )

    # Train LDA.
    lda_model, corpus, dictionary = train_lda(
        valid_processed_reviews,
        num_topics=num_topics,
        passes=passes
    )

    # Extract all LDA topics.
    raw_topics = []

    for topic_id in range(num_topics):

        topic_words = lda_model.show_topic(
            topic_id,
            topn=top_n_words
        )

        raw_topics.append(topic_words)

    # Generate topic names using representative reviews.
    topic_names = generate_topic_names(
        raw_topics,
        corpus,
        lda_model,
        valid_reviews
    )

    # Build final discovered topics.
    topics = []

    for topic_id, topic_words in enumerate(raw_topics):

        topic_naming = topic_names[topic_id]

        topics.append({
            "topic_id": topic_id + 1,
            "topic_name": topic_naming["topic_name"],
            "similarity_score": topic_naming["similarity_score"],
            "words": [
                {
                    "word": word,
                    "probability": round(
                        float(probability) * 100,
                        2
                    )
                }
                for word, probability in topic_words
            ]
        })

    # Document-topic distributions.
    document_topics = []

    for index, bow in enumerate(corpus):

        topic_distribution = lda_model.get_document_topics(
            bow,
            minimum_probability=0
        )

        review_topics = [
            {
                "topic_id": topic_id + 1,
                "probability": round(
                    float(probability) * 100,
                    2
                )
            }
            for topic_id, probability in topic_distribution
        ]

        original = valid_reviews[index]

        original_text = get_review_text(original)

        if isinstance(original, dict):
            sentiment = original.get("sentiment")
        else:
            sentiment = None

        document_topics.append({
            "review_number": index + 1,
            "original_review": original_text,
            "processed_text": (
                valid_processed_reviews[index]["processed_text"]
            ),
            "sentiment": sentiment,
            "topics": review_topics
        })

    # Evaluate topic coherence (processes=1 avoids multiprocessing.Pool
    # failures in serverless environments without /dev/shm).
    coherence_model = CoherenceModel(
        model=lda_model,
        texts=[
            review["processed_tokens"]
            for review in valid_processed_reviews
        ],
        dictionary=dictionary,
        coherence="c_v",
        processes=1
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

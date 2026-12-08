
from functools import lru_cache

from gensim.models import CoherenceModel
from sentence_transformers import SentenceTransformer, util

from services.text_preprocessing import preprocess_reviews_for_topics
from services.word_analysis import get_word_frequencies
from services.lda_model import train_lda


# --------------------------------------------------
# SEMANTIC TOPIC NAMING
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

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
    Load the sentence transformer once and cache
    the semantic embeddings of topic categories.
    """
    model = SentenceTransformer(MODEL_NAME)

    labels = list(TOPIC_CATEGORIES.keys())
    descriptions = list(TOPIC_CATEGORIES.values())

    category_embeddings = model.encode(
        descriptions,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    return model, labels, category_embeddings



def generate_topic_name(topic_words):
    model, labels, category_embeddings = get_topic_naming_resources()

    keywords = [word for word, _ in topic_words]

    topic_description = (
        "The main themes and concepts discussed in movie reviews are: "
        + ", ".join(keywords)
    )

    topic_embedding = model.encode(
        topic_description,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    similarities = util.cos_sim(
        topic_embedding,
        category_embeddings
    )[0]

    best_index = int(similarities.argmax().item())
    best_score = float(similarities[best_index].item())

    threshold = 0.28

    if best_score < threshold:
        return {
            "topic_name": "Unclassified Theme",
            "similarity_score": round(best_score, 4)
        }

    return {
        "topic_name": labels[best_index],
        "similarity_score": round(best_score, 4)
    }


# --------------------------------------------------
# LDA REVIEW ANALYSIS
# --------------------------------------------------

def analyze_reviews_with_lda(
    reviews,
    num_topics=3,
    passes=10,
    top_n_words=10
):

    # Extract review text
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
    processed_reviews = preprocess_reviews_for_topics(
        review_texts
    )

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

    # Extract topics and dynamically name them
    topics = []

    for topic_id in range(num_topics):

        topic_words = lda_model.show_topic(
            topic_id,
            topn=top_n_words
        )

        topic_naming = generate_topic_name(topic_words)

        topics.append({
            "topic_id": topic_id + 1,
            "topic_name": topic_naming["topic_name"],
            "similarity_score": topic_naming["similarity_score"],
            "words": [
                {
                    "word": word,
                    "probability": round(
                        float(probability) * 100, 2
                    )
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
                "probability": round(
                    float(probability) * 100, 2
                )
            }
            for topic_id, probability in topic_distribution
        ]

        original = valid_reviews[index]

        if isinstance(original, dict):
            original_text = (
                original.get("content")
                or original.get("review_text")
                or ""
            )
            sentiment = original.get("sentiment")
        else:
            original_text = original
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

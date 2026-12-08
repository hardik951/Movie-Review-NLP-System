
from services.text_preprocessing import preprocess_reviews
from services.lda_model import train_lda, get_document_topics


# Sample movie reviews
reviews = [
    "The actor delivered an amazing performance.",
    "The acting and character development were excellent.",
    "The storyline and plot were very interesting.",
    "The script and story had a wonderful ending.",
    "The music and soundtrack were absolutely beautiful.",
    "The background music and songs were excellent.",
    "The movie had brilliant cinematography and visuals.",
    "The visual effects and camera work were impressive.",
    "The actors performed their roles brilliantly.",
    "The story and screenplay were engaging."
]


# Step 1: Preprocess reviews
processed_reviews = preprocess_reviews(reviews)


# Step 2: Train LDA model
lda_model, corpus, dictionary = train_lda(
    processed_reviews,
    num_topics=3,
    passes=20
)


# Step 3: Display discovered topics
print("\nLDA Discovered Topics:\n")

for topic_id, topic_words in lda_model.print_topics(
    num_topics=3,
    num_words=5
):
    print(f"Topic {topic_id + 1}: {topic_words}")


# Step 4: Get document-topic distribution
document_topics = get_document_topics(lda_model, corpus)


# Step 5: Display topic distribution for each review
print("\nDocument-Topic Distribution:\n")

for review in document_topics:
    print(f"\nReview {review['review_number']}:")

    for topic in review["topics"]:
        print(
            f"Topic {topic['topic']}: "
            f"{topic['probability']}%"
        )

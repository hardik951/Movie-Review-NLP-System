from services.text_preprocessing import preprocess_reviews

reviews = [
    "This movie was absolutely amazing!",
    "The storyline was boring and disappointing.",
    "I did not enjoy the movie.",
    "The film was okay, nothing special."
]

results = preprocess_reviews(reviews)

for index, review in enumerate(results, start=1):
    print(f"\nReview {index}:")
    print("Original:", review["original_review"])
    print("Processed:", review["processed_text"])
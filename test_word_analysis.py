from services.text_preprocessing import preprocess_reviews
from services.word_analysis import get_word_frequencies

reviews = [
    "This movie was absolutely amazing!",
    "The movie storyline was boring and disappointing.",
    "I did not enjoy the movie.",
    "The movie was okay, nothing special."
]

processed_reviews = preprocess_reviews(reviews)

frequencies = get_word_frequencies(processed_reviews)

print("Most Frequent Words:")

for item in frequencies:
    print(f"{item['word']}: {item['frequency']}")
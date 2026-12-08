
from pathlib import Path


def load_movie_reviews(
    dataset_path="data/raw/review_polarity/txt_sentoken",
    max_per_class=None
):
    dataset_folder = Path(dataset_path)

    positive_folder = dataset_folder / "pos"
    negative_folder = dataset_folder / "neg"

    if not positive_folder.is_dir() or not negative_folder.is_dir():
        raise FileNotFoundError(
            f"Expected pos and neg folders inside {dataset_folder}"
        )

    reviews = []

    for folder, label in [
        (positive_folder, "positive"),
        (negative_folder, "negative")
    ]:
        files = sorted(folder.glob("*.txt"))

        if max_per_class is not None:
            files = files[:max_per_class]

        for file_path in files:
            try:
                text = file_path.read_text(
                    encoding="latin-1"
                ).strip()

                if text:
                    reviews.append({
                        "review_text": text,
                        "sentiment": label,
                        "source_file": file_path.name
                    })

            except OSError as error:
                print(f"Could not read {file_path.name}: {error}")

    if not reviews:
        raise ValueError("No valid reviews were loaded.")

    return reviews

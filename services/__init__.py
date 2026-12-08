
import os
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_BASE_URL = os.getenv(
    "TMDB_BASE_URL",
    "https://api.themoviedb.org/3"
)

retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

session = requests.Session()
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("https://", adapter)


def make_tmdb_request(endpoint: str, params=None):
    if not TMDB_API_KEY:
        raise ValueError("TMDB API key is missing.")

    request_params = {"api_key": TMDB_API_KEY}

    if params:
        request_params.update(params)

    response = session.get(
        f"{TMDB_BASE_URL}{endpoint}",
        params=request_params,
        timeout=30
    )

    response.raise_for_status()
    return response.json()


def search_movie(movie_name: str):
    return make_tmdb_request(
        "/search/movie",
        {"query": movie_name}
    )


def get_movie_reviews(movie_id: int, page: int = 1):
    return make_tmdb_request(
        f"/movie/{movie_id}/reviews",
        {"page": page}
    )


def get_all_movie_reviews(movie_id: int, max_pages: int = 10):
    first_page = get_movie_reviews(movie_id, page=1)

    all_reviews = first_page.get("results", [])
    total_pages = first_page.get("total_pages", 0)

    pages_to_fetch = min(total_pages, max_pages)

    for page in range(2, pages_to_fetch + 1):
        page_data = get_movie_reviews(movie_id, page=page)
        all_reviews.extend(page_data.get("results", []))

    return {
        "movie_id": movie_id,
        "total_pages_available": total_pages,
        "pages_fetched": pages_to_fetch,
        "total_reviews_available": first_page.get("total_results", 0),
        "total_reviews_retrieved": len(all_reviews),
        "reviews": all_reviews
    }

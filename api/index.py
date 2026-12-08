
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from services.tmdb_service import (
    search_movie,
    get_movie_reviews,
    get_all_movie_reviews
)

from services.dataset_loader import load_movie_reviews
from services.lda_analysis import analyze_reviews_with_lda


app = FastAPI(
    title="Movie Review NLP",
    description="Movie Review Analysis using NLP, LDA and LSI",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()

# --------------------------------------------------
# HOME AND HEALTH
# --------------------------------------------------

@router.get("/")
def home():
    return {
        "message": "Movie Review NLP API is running"
    }


@router.get("/health")
def health():
    return {"status": "healthy"}


# --------------------------------------------------
# TMDB MOVIE SEARCH
# --------------------------------------------------

@router.get("/movies/search")
def movie_search(
    query: str = Query(..., min_length=1)
):
    try:
        return search_movie(query)

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Movie search failed: {str(e)}"
        )


# --------------------------------------------------
# TMDB SINGLE-PAGE REVIEW RETRIEVAL
# --------------------------------------------------

@router.get("/movies/{movie_id}/reviews")
def movie_reviews(
    movie_id: int,
    page: int = Query(1, ge=1)
):
    try:
        return get_movie_reviews(movie_id, page)

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Movie review retrieval failed: {str(e)}"
        )


# --------------------------------------------------
# TMDB MULTI-PAGE LDA ANALYSIS
# --------------------------------------------------

@router.get("/movies/{movie_id}/lda-analysis")
def movie_lda_analysis(
    movie_id: int,
    max_pages: int = Query(10, ge=1, le=50),
    num_topics: int = Query(3, ge=2, le=10)
):
    try:
        review_data = get_all_movie_reviews(
            movie_id,
            max_pages=max_pages
        )

        reviews = review_data["reviews"]

        if not reviews:
            raise HTTPException(
                status_code=404,
                detail="No reviews available for this movie."
            )

        analysis = analyze_reviews_with_lda(
            reviews,
            num_topics=num_topics,
            passes=10,
            top_n_words=10
        )

        return {
            "source": "TMDB API",
            "movie_id": movie_id,
            "total_pages_available": review_data["total_pages_available"],
            "pages_fetched": review_data["pages_fetched"],
            "total_reviews_available": review_data["total_reviews_available"],
            "total_reviews_retrieved": review_data["total_reviews_retrieved"],
            "analysis": analysis
        }

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"TMDB review analysis failed: {str(e)}"
        )


# --------------------------------------------------
# CORNELL POLARITY DATASET - LDA ANALYSIS
# --------------------------------------------------

@router.get("/dataset/lda-analysis")
def dataset_lda_analysis(
    max_per_class: int = Query(1000, ge=10, le=1000),
    num_topics: int = Query(3, ge=2, le=10)
):
    try:
        # Load positive and negative reviews
        reviews = load_movie_reviews(
            max_per_class=max_per_class
        )

        if not reviews:
            raise HTTPException(
                status_code=404,
                detail="No reviews found in the dataset."
            )

        # Perform LDA analysis
        analysis = analyze_reviews_with_lda(
            reviews,
            num_topics=num_topics,
            passes=10,
            top_n_words=10
        )

        positive_count = sum(
            review["sentiment"] == "positive"
            for review in reviews
        )

        negative_count = sum(
            review["sentiment"] == "negative"
            for review in reviews
        )

        return {
            "source": "Cornell Polarity Dataset v2.0",
            "total_reviews_loaded": len(reviews),
            "positive_reviews": positive_count,
            "negative_reviews": negative_count,
            "analysis": analysis
        }

    except HTTPException:
        raise

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset LDA analysis failed: {str(e)}"
        )


app.include_router(router, prefix="/api")
app.include_router(router)

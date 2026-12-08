
"use client";

import { Suspense, useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "/api";

type MovieReview = {
  id: string;
  author: string;
  content: string;
  created_at: string;
  author_details?: {
    rating: number | null;
  };
};

type TopicWord = {
  word: string;
  probability: number;
};

type Topic = {
  topic_id: number;
  topic_name?: string;
  similarity_score?: number;
  words: TopicWord[];
};

type WordFrequency = {
  word: string;
  frequency: number;
};

type Analysis = {
  total_reviews_received: number;
  total_reviews_analyzed: number;
  num_topics: number;
  vocabulary_size: number;
  coherence_score: number;
  word_frequencies: WordFrequency[];
  discovered_topics: Topic[];
};

type MovieDetails = {
  title: string;
  release_date?: string;
  poster_path?: string | null;
  overview?: string;
};

function MovieAnalysisContent() {
  const params = useParams();
  const router = useRouter();
  const movieId = params.id as string;

  const [movie, setMovie] = useState<MovieDetails | null>(null);
  const [reviews, setReviews] = useState<MovieReview[]>([]);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [reviewCount, setReviewCount] = useState(10);

  useEffect(() => {
    async function loadMovie() {
      try {
        const response = await fetch(
          `${API_URL}/movies/search?query=${encodeURIComponent(movieId)}`
        );

        if (!response.ok) return;

        const data = await response.json();

        const selectedMovie = data.results?.find(
          (item: { id: number }) => item.id === Number(movieId)
        );

        if (selectedMovie) {
          setMovie(selectedMovie);
        }
      } catch (err) {
        console.error("Movie details error:", err);
      }
    }

    loadMovie();
  }, [movieId]);

  async function runAnalysis() {
    setLoading(true);
    setError("");
    setAnalysis(null);
    setReviews([]);

    try {
      const response = await fetch(
        `${API_URL}/movies/${movieId}/lda-analysis?max_pages=${reviewCount}&num_topics=3`
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Analysis failed.");
      }

      setAnalysis(data.analysis);
      setReviews(data.reviews ?? []);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to analyze movie reviews."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen bg-[#0b0d12] text-white">
      <nav className="flex items-center justify-between border-b border-white/10 px-8 py-5">
        <button
          onClick={() => router.push("/")}
          className="text-xl font-bold"
        >
          Reel<span className="text-indigo-400">ytics</span>
        </button>

        <button
          onClick={() => router.push("/")}
          className="text-sm text-gray-400 hover:text-white"
        >
          ← Back to Search
        </button>
      </nav>

      <section className="mx-auto max-w-6xl px-6 py-12">
        <div className="mb-10 flex flex-col gap-6 sm:flex-row">
          {movie?.poster_path && (
            <img
              src={`https://image.tmdb.org/t/p/w500${movie.poster_path}`}
              alt={movie.title}
              className="h-64 w-44 rounded-xl object-cover"
            />
          )}

          <div className="flex-1">
            <p className="mb-3 text-sm font-semibold uppercase tracking-widest text-indigo-400">
              Movie Review Analysis
            </p>

            <h1 className="text-4xl font-bold">
              {movie?.title || `Movie ID: ${movieId}`}
            </h1>

            <p className="mt-3 text-gray-400">
              {movie?.release_date || ""}
            </p>

            <p className="mt-4 max-w-2xl text-gray-400">
              {movie?.overview || "Analyze audience reviews using NLP."}
            </p>

            <div className="mt-6 flex flex-wrap items-center gap-3">
              <label htmlFor="reviewCount" className="text-sm text-gray-400">
                Maximum review pages:
              </label>

              <select
                id="reviewCount"
                value={reviewCount}
                onChange={(e) => setReviewCount(Number(e.target.value))}
                className="rounded-lg border border-white/10 bg-[#181a22] px-4 py-2"
              >
                <option value={1}>1 page</option>
                <option value={5}>5 pages</option>
                <option value={10}>10 pages</option>
                <option value={20}>20 pages</option>
              </select>

              <button
                onClick={runAnalysis}
                disabled={loading}
                className="rounded-lg bg-indigo-500 px-6 py-3 font-semibold transition hover:bg-indigo-600 disabled:opacity-50"
              >
                {loading ? "Analyzing..." : "Analyze Reviews"}
              </button>
            </div>
          </div>
        </div>

        {error && (
          <div className="mb-6 rounded-xl border border-red-500/20 bg-red-500/10 p-4 text-red-400">
            {error}
          </div>
        )}

        {loading && (
          <p className="py-10 text-center text-indigo-400">
            Processing movie reviews and discovering topics...
          </p>
        )}

        {analysis && (
          <div className="space-y-8">
            <h2 className="text-2xl font-bold">Analysis Overview</h2>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                {
                  label: "Reviews Received",
                  value: analysis.total_reviews_received,
                },
                {
                  label: "Reviews Analyzed",
                  value: analysis.total_reviews_analyzed,
                },
                {
                  label: "Vocabulary Size",
                  value: analysis.vocabulary_size,
                },
                {
                  label: "Coherence Score",
                  value: analysis.coherence_score?.toFixed(4),
                },
              ].map((item) => (
                <div
                  key={item.label}
                  className="rounded-xl border border-white/10 bg-white/5 p-6"
                >
                  <p className="text-sm text-gray-400">{item.label}</p>
                  <h3 className="mt-3 text-3xl font-bold text-indigo-400">
                    {item.value ?? "N/A"}
                  </h3>
                </div>
              ))}
            </div>

            <section className="rounded-xl border border-white/10 bg-white/5 p-6">
              <h2 className="mb-5 text-xl font-bold">
                Most Frequent Words
              </h2>

              <div className="space-y-4">
                {analysis.word_frequencies?.map((item) => (
                  <div key={item.word}>
                    <div className="mb-1 flex justify-between text-sm">
                      <span>{item.word}</span>
                      <span className="text-gray-400">
                        {item.frequency}
                      </span>
                    </div>

                    <div className="h-2 overflow-hidden rounded-full bg-white/10">
                      <div
                        className="h-full rounded-full bg-indigo-500"
                        style={{
                          width: `${
                            (item.frequency /
                              Math.max(
                                ...analysis.word_frequencies.map(
                                  (word) => word.frequency
                                ),
                                1
                              )) *
                            100
                          }%`,
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section>
              <h2 className="mb-5 text-2xl font-bold">
                Discovered Topics
              </h2>

              <div className="grid gap-5 md:grid-cols-3">
                {analysis.discovered_topics?.map((topic) => (
                  <div
                    key={topic.topic_id}
                    className="rounded-xl border border-white/10 bg-white/5 p-6"
                  >
                    <h3 className="mb-2 text-lg font-bold text-indigo-400">
                      {topic.topic_name || `Topic ${topic.topic_id}`}
                    </h3>

                    {typeof topic.similarity_score === "number" && (
                      <p className="mb-4 text-xs text-gray-500">
                        Semantic similarity: {topic.similarity_score.toFixed(4)}
                      </p>
                    )}

                    <div className="flex flex-wrap gap-2">
                      {topic.words.map((word) => (
                        <span
                          key={word.word}
                          className="rounded-lg bg-indigo-500/10 px-3 py-2 text-sm text-indigo-300"
                        >
                          {word.word}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="rounded-xl border border-white/10 bg-white/5 p-6">
              <h2 className="text-xl font-bold">Model Information</h2>
              <p className="mt-3 text-sm text-gray-400">
                Topic modeling algorithm: Latent Dirichlet Allocation (LDA)
              </p>
              <p className="mt-2 text-sm text-gray-400">
                Topic naming: Sentence Transformer (all-MiniLM-L6-v2)
              </p>
              <p className="mt-2 text-sm text-gray-400">
                Number of topics: {analysis.num_topics}
              </p>
              <p className="mt-2 text-sm text-gray-400">
                Coherence metric: C_v
              </p>
            </section>
          </div>
        )}
      </section>
    </main>
  );
}

export default function MovieAnalysisPage() {
  return (
    <Suspense
      fallback={
        <main className="min-h-screen bg-[#0b0d12] text-white flex items-center justify-center">
          <p className="text-gray-400">Loading movie analysis...</p>
        </main>
      }
    >
      <MovieAnalysisContent />
    </Suspense>
  );
}


"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "/api";

type Movie = {
  id: number;
  title: string;
  release_date?: string;
  overview?: string;
  poster_path?: string | null;
  vote_average?: number;
  vote_count?: number;
};

export default function Home() {
  const router = useRouter();

  const [query, setQuery] = useState("");
  const [movies, setMovies] = useState<Movie[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function searchMovies(e: React.FormEvent) {
    e.preventDefault();

    if (!query.trim()) return;

    setLoading(true);
    setError("");
    setMovies([]);

    try {
      const response = await fetch(
        `${API_URL}/movies/search?query=${encodeURIComponent(query)}`
      );

      if (!response.ok) {
        throw new Error("Movie search failed.");
      }

      const data = await response.json();

      const results: Movie[] = data.results ?? [];

      // Prioritize exact title matches and then popularity.
      const sortedMovies = [...results].sort((a, b) => {
        const aExact = a.title.toLowerCase() === query.trim().toLowerCase();
        const bExact = b.title.toLowerCase() === query.trim().toLowerCase();

        if (aExact !== bExact) {
          return aExact ? -1 : 1;
        }

        return (b.vote_count ?? 0) - (a.vote_count ?? 0);
      });

      setMovies(sortedMovies);

      if (sortedMovies.length === 0) {
        setError("No movies found. Try another title.");
      }
    } catch (err) {
      console.error(err);
      setError(
        "Unable to connect to the backend. Make sure FastAPI is running."
      );
    } finally {
      setLoading(false);
    }
  }

  function openMovieAnalysis(movie: Movie) {
    router.push(`/movie/${movie.id}`);
  }

  return (
    <main className="min-h-screen bg-[#0b0d12] text-white">
      {/* Navigation */}
      <nav className="border-b border-white/10 px-8 py-5">
        <h1 className="text-xl font-bold tracking-wide">
          Reel<span className="text-indigo-400">ytics</span>
        </h1>
      </nav>

      {/* Hero Section */}
      <section className="mx-auto max-w-5xl px-6 py-24">
        <div className="mb-12 text-center">
          <p className="mb-4 text-sm font-semibold uppercase tracking-[0.3em] text-indigo-400">
            Movie Review Intelligence
          </p>

          <h2 className="text-4xl font-bold md:text-6xl">
            Understand what viewers
            <span className="block text-indigo-400">really think.</span>
          </h2>

          <p className="mx-auto mt-6 max-w-xl text-gray-400">
            Analyze movie reviews using Natural Language Processing.
            Discover sentiment, frequent words, and hidden topics.
          </p>
        </div>

        {/* Search */}
        <form
          onSubmit={searchMovies}
          className="mx-auto flex max-w-2xl gap-3"
        >
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search for a movie..."
            className="min-w-0 flex-1 rounded-xl border border-white/10 bg-white/5 px-5 py-4 outline-none transition focus:border-indigo-400"
          />

          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="rounded-xl bg-indigo-500 px-6 py-4 font-semibold transition hover:bg-indigo-600 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Searching..." : "Search"}
          </button>
        </form>

        {/* Error */}
        {error && (
          <p className="mt-6 text-center text-red-400">{error}</p>
        )}

        {/* Search Results */}
        {movies.length > 0 && (
          <div className="mt-14">
            <div className="mb-6 flex items-center justify-between">
              <h3 className="text-xl font-semibold">Search Results</h3>
              <span className="text-sm text-gray-500">
                {movies.length} movies found
              </span>
            </div>

            <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {movies.map((movie) => (
                <div
                  key={movie.id}
                  className="group overflow-hidden rounded-xl border border-white/10 bg-white/5 transition hover:-translate-y-1 hover:border-indigo-400/50"
                >
                  {/* Poster */}
                  {movie.poster_path ? (
                    <img
                      src={`https://image.tmdb.org/t/p/w500${movie.poster_path}`}
                      alt={movie.title}
                      className="h-72 w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-72 items-center justify-center bg-white/5 text-gray-500">
                      No poster available
                    </div>
                  )}

                  {/* Movie Details */}
                  <div className="p-5">
                    <h3 className="text-lg font-semibold">
                      {movie.title}
                    </h3>

                    <div className="mt-2 flex items-center justify-between text-sm text-gray-400">
                      <span>
                        {movie.release_date
                          ? movie.release_date.substring(0, 4)
                          : "Year unavailable"}
                      </span>

                      {movie.vote_average !== undefined &&
                        movie.vote_average > 0 && (
                          <span className="text-yellow-400">
                            ★ {movie.vote_average.toFixed(1)}/10
                          </span>
                        )}
                    </div>

                    <p className="mt-3 line-clamp-3 text-sm leading-relaxed text-gray-400">
                      {movie.overview || "No overview available."}
                    </p>

                    {/* Analysis Button */}
                    <button
                      onClick={() => openMovieAnalysis(movie)}
                      className="mt-5 w-full rounded-lg bg-indigo-500 px-4 py-3 font-semibold transition hover:bg-indigo-600"
                    >
                      View Analysis →
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>
    </main>
  );
}

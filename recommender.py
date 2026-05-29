"""
Hybrid Recommendation Engine
Combines Content-Based Filtering (TF-IDF + Cosine Similarity),
Popularity Weighting, and Collaborative-style User Rating Boosting.
"""

import pandas as pd
import ast
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


class HybridRecommender:
    """
    Three recommendation modes:
      1. content_recommend  – pure TF-IDF cosine similarity on
                              overview + genres + keywords + cast + director
      2. popularity_recommend – content similarity weighted by vote_average
                                and popularity (Bayesian average)
      3. recommend (hybrid) – content score + popularity score + optional
                              user-rating boost (collaborative signal)
    """

    def __init__(self, csv_path: str = "tmdb_5000_movies.csv"):
        self._load_and_process(csv_path)
        self._build_tfidf()
        self._build_popularity_scores()

    # ──────────────────────────────────────────
    #  Data loading & feature engineering
    # ──────────────────────────────────────────

    def _load_and_process(self, csv_path: str):
        movies = pd.read_csv(csv_path, encoding="utf-8")
        movies.columns = movies.columns.str.lower().str.strip()

        keep = ["title", "overview", "genres", "keywords",
                "cast", "crew", "vote_average", "vote_count",
                "runtime", "budget", "popularity", "release_date"]
        available = [c for c in keep if c in movies.columns]
        movies = movies[available].copy()
        movies.dropna(subset=["title", "overview"], inplace=True)
        movies.reset_index(drop=True, inplace=True)

        # Clean titles
        movies["title"] = (
            movies["title"]
            .astype(str)
            .str.replace("\ufeff", "", regex=False)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        # Extract genres
        if "genres" in movies.columns:
            movies["genres_str"] = movies["genres"].apply(self._extract_names)
        else:
            movies["genres_str"] = ""

        # Extract keywords
        if "keywords" in movies.columns:
            movies["keywords_str"] = movies["keywords"].apply(self._extract_names)
        else:
            movies["keywords_str"] = ""

        # Extract cast (top 5)
        if "cast" in movies.columns:
            movies["cast_str"] = movies["cast"].apply(
                lambda x: self._extract_names(x, limit=5))
        else:
            movies["cast_str"] = ""

        # Extract director from crew
        if "crew" in movies.columns:
            movies["director"] = movies["crew"].apply(self._extract_director)
        else:
            movies["director"] = ""

        # Extract release year
        if "release_date" in movies.columns:
            movies["year"] = pd.to_datetime(
                movies["release_date"], errors="coerce").dt.year.fillna(0).astype(int)
        else:
            movies["year"] = 0

        # Composite content feature (weighted repetition = boosting)
        movies["content"] = (
            movies["overview"].fillna("") + " " +
            movies["genres_str"] + " " + movies["genres_str"] + " " +  # 2× genre boost
            movies["keywords_str"] + " " +
            movies["cast_str"] + " " +
            movies["director"] + " " + movies["director"]              # 2× director boost
        )

        self.movies = movies

        # Case-insensitive lookup index
        self.indices = pd.Series(
            movies.index,
            index=movies["title"].str.lower().str.strip()
        ).drop_duplicates()

    @staticmethod
    def _extract_names(cell, limit=None):
        try:
            items = ast.literal_eval(cell)
            names = [i["name"] for i in items if "name" in i]
            if limit:
                names = names[:limit]
            return " ".join(names)
        except Exception:
            return ""

    @staticmethod
    def _extract_director(crew_cell):
        try:
            crew = ast.literal_eval(crew_cell)
            for person in crew:
                if person.get("job") == "Director":
                    return person.get("name", "")
        except Exception:
            pass
        return ""

    # ──────────────────────────────────────────
    #  TF-IDF matrix
    # ──────────────────────────────────────────

    def _build_tfidf(self):
        tfidf = TfidfVectorizer(stop_words="english", max_features=25000)
        self.tfidf_matrix = tfidf.fit_transform(self.movies["content"])
        # Full cosine sim pre-computation (fine for ~5 k movies)
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    # ──────────────────────────────────────────
    #  Popularity / quality scores
    # ──────────────────────────────────────────

    def _build_popularity_scores(self):
        m = self.movies
        # Bayesian weighted rating: WR = (v/(v+min_v)) * R + (min_v/(v+min_v)) * C
        min_votes = m["vote_count"].quantile(0.70) if "vote_count" in m.columns else 0
        C = m["vote_average"].mean() if "vote_average" in m.columns else 7.0

        def weighted_rating(row):
            v = row.get("vote_count", 0)
            R = row.get("vote_average", C)
            return (v / (v + min_votes)) * R + (min_votes / (v + min_votes)) * C

        self.movies["wr_score"] = self.movies.apply(weighted_rating, axis=1)

        # Normalise to [0, 1]
        scaler = MinMaxScaler()
        self.movies["wr_norm"] = scaler.fit_transform(
            self.movies[["wr_score"]])
        if "popularity" in self.movies.columns:
            self.movies["pop_norm"] = scaler.fit_transform(
                self.movies[["popularity"]])
        else:
            self.movies["pop_norm"] = self.movies["wr_norm"]

    # ──────────────────────────────────────────
    #  Internal helpers
    # ──────────────────────────────────────────

    def _find_index(self, movie_title: str):
        """Return (idx, matched_title) or (None, None)."""
        key = str(movie_title).strip().lower()
        if key in self.indices:
            idx = self.indices[key]
            return idx, self.movies["title"].iloc[idx]
        # Partial match fallback
        mask = self.movies["title"].str.lower().str.contains(key, regex=False, na=False)
        matches = self.movies[mask]
        if matches.empty:
            return None, None
        idx = matches.index[0]
        return idx, self.movies["title"].iloc[idx]

    def _base_sim_scores(self, idx, n_extra=50):
        """Return sorted list of (movie_idx, cosine_score)."""
        sims = list(enumerate(self.cosine_sim[idx]))
        sims = sorted(sims, key=lambda x: x[1], reverse=True)
        return sims[1: n_extra + 1]

    RESULT_COLS = ["title", "vote_average", "vote_count", "runtime",
                   "budget", "popularity", "genres_str", "overview",
                   "year", "director", "cast_str", "wr_score"]

    def _safe_cols(self):
        return [c for c in self.RESULT_COLS if c in self.movies.columns]

    # ──────────────────────────────────────────
    #  Public recommendation methods
    # ──────────────────────────────────────────

    def content_recommend(self, movie_title: str, n: int = 10) -> pd.DataFrame:
        """Pure content-based (TF-IDF cosine similarity)."""
        idx, matched = self._find_index(movie_title)
        if idx is None:
            return pd.DataFrame()
        sims = self._base_sim_scores(idx, n_extra=n * 3)
        top_idx = [i for i, _ in sims[:n]]
        return self.movies[self._safe_cols()].iloc[top_idx].reset_index(drop=True)

    def popularity_recommend(self, movie_title: str, n: int = 10) -> pd.DataFrame:
        """Content similarity re-ranked by Bayesian quality score."""
        idx, matched = self._find_index(movie_title)
        if idx is None:
            return pd.DataFrame()
        sims = self._base_sim_scores(idx, n_extra=n * 5)
        results = []
        for i, sim_score in sims:
            wr = self.movies["wr_norm"].iloc[i]
            combined = 0.6 * sim_score + 0.4 * wr
            results.append((i, combined))
        results.sort(key=lambda x: x[1], reverse=True)
        top_idx = [i for i, _ in results[:n]]
        return self.movies[self._safe_cols()].iloc[top_idx].reset_index(drop=True)

    def recommend(self, movie_title: str, n: int = 10,
                  user_ratings: dict = None) -> pd.DataFrame:
        """
        Hybrid: content similarity + quality + optional user-rating boost.
        user_ratings: {movie_title: 1-5}
        """
        idx, matched = self._find_index(movie_title)
        if idx is None:
            return pd.DataFrame()
        sims = self._base_sim_scores(idx, n_extra=min(n * 8, 200))

        # Build user preference vector from ratings
        liked_genres = set()
        liked_directors = set()
        if user_ratings:
            for title, rating in user_ratings.items():
                if rating >= 4:
                    uidx, _ = self._find_index(title)
                    if uidx is not None:
                        liked_genres.update(
                            self.movies["genres_str"].iloc[uidx].split())
                        d = self.movies["director"].iloc[uidx] if "director" in self.movies.columns else ""
                        if d:
                            liked_directors.add(d.lower())

        results = []
        for i, sim_score in sims:
            wr = self.movies["wr_norm"].iloc[i]
            pop = self.movies["pop_norm"].iloc[i]
            # Personalisation boost
            boost = 0.0
            if liked_genres:
                movie_genres = set(self.movies["genres_str"].iloc[i].split())
                overlap = len(liked_genres & movie_genres) / max(len(liked_genres), 1)
                boost += 0.1 * overlap
            if liked_directors and "director" in self.movies.columns:
                d = self.movies["director"].iloc[i].lower()
                if d in liked_directors:
                    boost += 0.05
            combined = 0.55 * sim_score + 0.25 * wr + 0.10 * pop + boost
            results.append((i, combined))

        results.sort(key=lambda x: x[1], reverse=True)
        top_idx = [i for i, _ in results[:n]]
        return self.movies[self._safe_cols()].iloc[top_idx].reset_index(drop=True)

    # ──────────────────────────────────────────
    #  Utility methods
    # ──────────────────────────────────────────

    def get_movie_info(self, title: str) -> dict | None:
        idx, matched = self._find_index(title)
        if idx is None:
            return None
        row = self.movies[self._safe_cols()].iloc[idx]
        return row.to_dict()

    def get_trending(self, n: int = 10) -> list:
        top = self.movies.nlargest(n, "pop_norm")[self._safe_cols()]
        return top.to_dict("records")

    def get_top_rated(self, n: int = 10) -> list:
        top = self.movies.nlargest(n, "wr_score")[self._safe_cols()]
        return top.to_dict("records")

    def search_movies(self, query: str, n: int = 20) -> list:
        q = query.strip().lower()
        mask = (
            self.movies["title"].str.lower().str.contains(q, regex=False, na=False) |
            self.movies["genres_str"].str.lower().str.contains(q, regex=False, na=False) |
            self.movies["overview"].str.lower().str.contains(q, regex=False, na=False)
        )
        results = self.movies[mask][self._safe_cols()].head(n)
        return results.to_dict("records")

    def autocomplete(self, query: str, n: int = 8) -> list:
        q = query.strip().lower()
        mask = self.movies["title"].str.lower().str.startswith(q, na=False)
        results = self.movies[mask]["title"].head(n).tolist()
        if len(results) < n:
            mask2 = (self.movies["title"].str.lower().str.contains(q, regex=False, na=False)
                     & ~mask)
            results += self.movies[mask2]["title"].head(n - len(results)).tolist()
        return results[:n]

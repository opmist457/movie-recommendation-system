import streamlit as st
import pandas as pd
import pickle
import requests
import time

import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data

@st.cache_resource
def load_model_artifacts(df):
    """
    Loads tfidf, cosine similarity, and indices if available.
    Otherwise recomputes everything once and saves.
    """

    tfidf_path = "artifacts/tfidf_vectorizer.pkl"
    sim_path = "artifacts/cosine_sim.pkl"
    indices_path = "artifacts/indices.pkl"

    try:
        with open(tfidf_path, "rb") as f:
            tfidf = pickle.load(f)

        with open(sim_path, "rb") as f:
            similarity = pickle.load(f)

        with open(indices_path, "rb") as f:
            indices = pickle.load(f)

        return tfidf, similarity, indices

    except FileNotFoundError:
        st.warning("Model artifacts not found. Computing once...")

        # --- TF-IDF ---
        tfidf = TfidfVectorizer(
            stop_words="english",
            min_df=2
        )

        tfidf_matrix = tfidf.fit_transform(df["soup"])

        # --- Cosine similarity ---
        similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)

        # --- Indices ---
        indices = pd.Series(df.index, index=df["title"]).drop_duplicates()

        # --- Save artifacts ---
        os.makedirs("artifacts", exist_ok=True)

        with open(tfidf_path, "wb") as f:
            pickle.dump(tfidf, f)

        with open(sim_path, "wb") as f:
            pickle.dump(similarity, f)

        with open(indices_path, "wb") as f:
            pickle.dump(indices, f)

        return tfidf, similarity, indices


df = pd.read_csv("artifacts/movies_cleaned.csv")

tfidf, similarity, indices = load_model_artifacts(df)


# ---------------- TMDB CONFIG ----------------
TMDB_API_KEY = st.secrets["TMDB_API_KEY"]
TMDB_BASE = "https://api.themoviedb.org/3"
POSTER_BASE = "https://image.tmdb.org/t/p/w500"


@st.cache_data(show_spinner=False)
def fetch_movie_details(movie_row, retries=4, delay=1.2):
    """
    Fetch poster + IMDb link using TMDB ID (most reliable)
    Safely handles IMDb ID padding and poster validation
    """

    tmdb_id = movie_row.get('tmdbId')
    imdb_id = movie_row.get('imdbId')

    # -------- IMDb URL (future-proof) --------
    imdb_url = None
    if pd.notna(imdb_id):
        try:
            imdb_url = f"https://www.imdb.com/title/tt{int(imdb_id):07d}/"
        except:
            imdb_url = None

    # -------- TMDB Poster Fetch --------
    if pd.notna(tmdb_id):
        tmdb_url = f"{TMDB_BASE}/movie/{int(tmdb_id)}"

        for _ in range(retries):
            try:
                r = requests.get(
                    tmdb_url,
                    params={"api_key": TMDB_API_KEY},
                    timeout=5
                )
                r.raise_for_status()
                data = r.json()

                poster_path = data.get("poster_path")
                if not poster_path:
                    return None, imdb_url

                poster_url = POSTER_BASE + poster_path

                # 🔍 Validate image URL (THIS FIXES YOUR ISSUE)
                img_check = requests.head(poster_url, timeout=5)
                if img_check.status_code == 200:
                    return poster_url, imdb_url

            except requests.exceptions.RequestException:
                time.sleep(delay)

    return None, imdb_url




def recommend(title, n=10):
    if title not in indices:
        return []

    idx = indices[title]
    sim_scores = list(enumerate(similarity[idx]))

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    top = sim_scores[1:n+1]

    recommendations = [df.iloc[i[0]].title for i in top]
    return recommendations

def search_movie(title, df):
    title_clean = title.strip().lower()
    matches = df[df['title'].str.lower().str.contains(title_clean)]

    if matches.empty:
        return {"status": "not_found", "movie": None, "years": None, "suggestions": None}

    if len(matches) == 1:
        return {"status": "found_single", "movie": matches.iloc[0], "years": None, "suggestions": None}

    # multiple matches → return available years and top 20 suggestions
    years = matches['release_year'].dropna().astype(int).unique().tolist()
    return {"status": "need_year", "movie": None, "years": years, "suggestions": matches[['title','release_year']].head(20)}



st.title("🎬 Movie Recommendation System")

user_input = st.text_input("Enter a movie name")

selected_movie = None

if user_input:
    result = search_movie(user_input, df)

    # 1️⃣ Single match
    if result['status'] == 'found_single':
        selected_movie = result['movie']
        st.success(f"Movie found: {selected_movie['title']}")

    # 2️⃣ Multiple titles → ask year
    elif result['status'] == 'need_year':
        st.info("Multiple movies found with the same name.")

        year = st.selectbox(
            "Select release year:",
            result['years']
        )

        same_year_movies = df[
            (df['title'].str.lower().str.contains(user_input.lower())) &
            (df['release_year'] == year)
        ]

        # 2️⃣a Only one movie in that year
        if len(same_year_movies) == 1:
            selected_movie = same_year_movies.iloc[0]
            st.success(f"Movie selected: {selected_movie['title']}")

        # 2️⃣b Same name + same year → ask IMDb ID
        else:
            st.warning("Multiple movies found with same name and year.")

            display_df = same_year_movies[
                ['title', 'release_year', 'imdbId', 'vote_average']
            ].rename(columns={
                'vote_average': 'IMDb/TMDB Rating'
            })

            st.dataframe(display_df, width="stretch")

            imdb_choice = st.selectbox(
                "Select movie by IMDb ID:",
                same_year_movies['imdbId'].astype(str).tolist()
            )

            selected_movie = same_year_movies[
                same_year_movies['imdbId'].astype(str) == imdb_choice
            ].iloc[0]

            st.success(
                f"Movie selected: {selected_movie['title']} (IMDb ID: {imdb_choice})"
            )

    # 3️⃣ Not found
    else:
        st.error("Movie not found.")

    # 🔥 Recommendation step
    if selected_movie is not None:
        recommendations = recommend(selected_movie['title'], n=10)

        if recommendations:
          st.subheader("Top 10 Recommended Movies")

          cols = st.columns(5)

          for idx, movie in enumerate(recommendations):
            movie_row = df[df['title'] == movie].iloc[0]
            year = int(movie_row['release_year'])

            with cols[idx % 5]:
              with st.container(border=True):
                with st.spinner("Loading poster..."):
                    poster, imdb_link = fetch_movie_details(movie_row)

                if poster:
                    st.image(poster, width=200)
                else:
                    st.text("Poster not found")

                if imdb_link:
                    st.markdown(f"[IMDb Page]({imdb_link})")
                st.markdown(f"**{movie} ({year})**")

               


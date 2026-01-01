import pandas as pd

# Load datasets
links = pd.read_csv("data/links_small.csv")   
metadata = pd.read_csv("data/movies_metadata.csv", low_memory=False)
movies_ml = pd.read_csv("data/movies.csv")    # MovieLens title & genres

# Convert tmdbId into numeric so it merges correctly
links['tmdbId'] = pd.to_numeric(links['tmdbId'], errors='coerce')
links = links.dropna(subset=['tmdbId'])
links['tmdbId'] = links['tmdbId'].astype(int)

# Convert metadata id into integer type
metadata['id'] = pd.to_numeric(metadata['id'], errors='coerce')
metadata = metadata.dropna(subset=['id'])
metadata['id'] = metadata['id'].astype(int)

# Merge 1 → links_small to metadata (TMDB filtered to ML intersection list)
merged = links.merge(metadata, left_on='tmdbId', right_on='id')

# Merge 2 → attach MovieLens movie title + genres
merged = merged.merge(movies_ml, on='movieId')

print("Final shape:", merged.shape)
merged.head()



df = merged.copy()

df = df.rename(columns={'title_y':'title'})
df = df.drop(columns=['title_x'])
df.head()

drop_cols = [
    'adult','belongs_to_collection','homepage','id','imdb_id',
    'spoken_languages','video'
]

df = df.drop(columns=drop_cols)

df['genres'] = df['genres_y']
df = df.drop(columns=['genres_x','genres_y'])
df.head()

df['overview'] = df['overview'].fillna('')
print(df.shape)

df['soup'] = df['overview'] + ' ' + df['genres']
df.head()

# Strip spaces and lowercase all titles
df['title'] = df['title'].str.strip()

# Ensure release_date and release_year exist
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['release_year'] = df['release_date'].dt.year.astype('Int64')

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    stop_words='english',
    min_df=2
)

tfidf_matrix = tfidf.fit_transform(df['soup'])

from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)

indices = pd.Series(df.index, index=df['title']).drop_duplicates()

import pickle
# Save everything
with open('artifacts/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

with open('artifacts/cosine_sim.pkl', 'wb') as f:
    pickle.dump(similarity, f)

with open('artifacts/indices.pkl', 'wb') as f:
    pickle.dump(indices, f)

# Save cleaned dataframe (optional)
df.to_csv('artifacts/movies_cleaned.csv', index=False)
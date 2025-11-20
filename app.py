
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------
# Load dataset safely
# -------------------------------------
@st.cache_data
def load_movies():
    path = r"C:\Users\LOQ\Downloads\ml-32m\ml-32m\movies.csv"
    movies = pd.read_csv(path)
    movies["genres"] = movies["genres"].fillna("")
    
    # combine only title + genres (lightweight)
    movies["combined"] = (
        movies["title"].fillna('') + " " +
        movies["genres"].fillna('')
    )
    return movies

movies = load_movies()

# -------------------------------------
# Create TF-IDF vectors
# -------------------------------------
@st.cache_resource
def build_tfidf():
    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(movies["combined"])
    return tfidf, matrix

tfidf, tfidf_matrix = build_tfidf()

# -------------------------------------
# Recommend movie function
# -------------------------------------
def recommend_movie(title):
    title = title.lower()

    # partial matching
    matches = movies[movies["title"].str.lower().str.contains(title, na=False)]

    if matches.empty:
        return ["Movie not found in database"]

    # take the first best match
    movie_index = matches.index[0]

    # compute similarity only with this movie (memory safe)
    movie_vector = tfidf_matrix[movie_index]
    scores = cosine_similarity(movie_vector, tfidf_matrix).flatten()

    # top 10 similar movies (skip itself)
    top_indices = scores.argsort()[::-1][1:11]

    return movies.iloc[top_indices]["title"].tolist()

# -------------------------------------
# Streamlit UI
# -------------------------------------
st.title("🎬 Movie Recommendation System (Lightweight Version)")
st.write("Enter a movie name to get similar recommendations")

movie_input = st.text_input("Movie Name")

if st.button("Recommend"):
    if movie_input.strip() == "":
        st.error("Please enter a movie name.")
    else:
        results = recommend_movie(movie_input)
        st.subheader("Recommended Movies:")
        
        for r in results:
            st.write("✔ " + r)

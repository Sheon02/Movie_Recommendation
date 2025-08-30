from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# -----------------------
# Load Dataset
# -----------------------
movies = pd.read_csv("movies_combined.csv")

# Preprocess: combine text features
movies['combined_features'] = (
    movies['title'].astype(str) + " " +
    movies['genres'].astype(str) + " " +
    movies['year'].astype(str)
)

# Build TF-IDF matrix
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(movies['combined_features'])


# -----------------------
# Routes
# -----------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    """Get top 10 recommended movies based on user query"""
    user_input = request.json.get("query", "")

    if not user_input.strip():
        return jsonify([])

    # Convert user query into TF-IDF vector
    query_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # Get top 10 similar movies
    top_indices = similarity.argsort()[-10:][::-1]
    results = movies.iloc[top_indices][["title", "genres", "year", "avg_rating"]]

    # Convert genres string into readable format
    results["genres"] = results["genres"].apply(
        lambda g: ", ".join(eval(g)) if isinstance(g, str) and g.startswith("[") else g
    )

    return jsonify(results.to_dict(orient="records"))


@app.route("/random", methods=["GET"])
def random_movies():
    """Return 50 random movies from dataset"""
    sample = movies.sample(50)[["title", "genres", "year", "avg_rating"]]

    # Convert genres string into readable format
    sample["genres"] = sample["genres"].apply(
        lambda g: ", ".join(eval(g)) if isinstance(g, str) and g.startswith("[") else g
    )

    return jsonify(sample.to_dict(orient="records"))


# -----------------------
# Run App
# -----------------------
if __name__ == "__main__":
    app.run(debug=True)

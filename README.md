# <b>Movie Recommendation Engine - Backend System<b>
This document provides a detailed, step-by-step explanation of the backend code for a content-based movie recommendation system built with Flask and Scikit-learn.

## 🎯 Overview
This is a Content-Based Filtering recommendation system. It recommends movies by analyzing the content (title, genres, release year) of the movies in the dataset and finding items that are most similar to a user's textual query. It does not rely on user rating history or collaborative data.

## 📁 Project Structure
<br>
/your-project-folder/<br>
│<br>
├── app.py                 # Main Flask application<br>
├── movies_combined.csv    # Dataset containing movie information<br>
├── templates/<br>
│   └── index.html         # Frontend HTML page<br>
└── (virtual environment files)<br>
<br>

## 🧠 How It Works: A Step-by-Step Breakdown

The system operates in two main phases:

**Initialization Phase:** Loading and preparing the data when the server starts.

**Recommendation Phase:** Processing a user's request in real-time.

### Phase 1: Initialization (Server Start)
This phase happens once when app.py is run and the Flask server starts. Its goal is to get the data ready for fast similarity calculations.

**Step 1: Load the Dataset**

movies = pd.read_csv("movies_combined.csv")<br>
The code loads the movie database from a CSV file into a Pandas DataFrame. The dataset is expected to have at least the following columns: title, genres, year, and avg_rating.

**Step 2: Create a Combined Text Feature**

movies['combined_features'] = (<br>
    movies['title'].astype(str) + " " +<br>
    movies['genres'].astype(str) + " " +<br>
    movies['year'].astype(str)<br>
)<br>
To effectively compare movies, the system combines all relevant textual information into a single string for each movie.<br>
<br>
Example: For Inception (2010), the combined_features string might look like: "Inception ['Action', 'Adventure', 'Sci-Fi'] 2010".<br>
<br>
Why? This allows the algorithm to consider the title, all genres, and the release year simultaneously when determining similarity.<br>
<br>
**Step 3: Vectorization - Converting Text to Numbers**<br>
<br>
vectorizer = TfidfVectorizer(stop_words="english")<br>
tfidf_matrix = vectorizer.fit_transform(movies['combined_features'])<br>
This is the most critical preparation step. Computers understand numbers, not words. Here, we convert the text data into a numerical format.<br>

**TfidfVectorizer** is a technique from natural language processing.<br>

TF (Term Frequency): How frequently a word appears in a single movie's description.<br>

IDF (Inverse Document Frequency): Downscales words that appear very frequently across all movies (e.g., "the", "a") because they are less informative. It highlights words that are unique to certain movies (e.g., "noir", "sci-fi").<br>

**fit_transform()** does two things:<br>

fit: It learns the vocabulary from the entire combined_features column.<br>

transform: It converts the text of every movie into a TF-IDF vector, based on the learned vocabulary.<br>

The output, tfidf_matrix, is a large matrix where:<br>

Each row represents a movie.<br>

Each column represents a unique word from the entire dataset.<br>

Each cell contains the TF-IDF score for a specific word in a specific movie.<br>

At the end of this phase, the vectorizer object (now trained) and the tfidf_matrix are stored in memory, ready to process user requests.<br>

### Phase 2: Recommendation (Real-Time Request Processing)<br>
This phase is triggered each time a user submits a query. The /recommend route handles this POST request.<br>

**Step 1: Receive the User Query**<br>
user_input = request.json.get("query", "")<br>
The user's input (e.g., "comedy adventure from the 80s") is extracted from the JSON payload of the incoming HTTP request.<br>

**Step 2: Vectorize the User Query**<br>
query_vec = vectorizer.transform([user_input])<br>
The same pre-trained vectorizer is used to transform the user's query into a TF-IDF vector.<br>

Key Point: It uses the vocabulary learned during the initialization phase. This ensures the user's query is projected into the same mathematical space as all the movies, making them comparable.<br>

**Step 3: Calculate Similarity**<br>
similarity = cosine_similarity(query_vec, tfidf_matrix).flatten()<br>
This step finds the most relevant movies by measuring the mathematical similarity between the user's query vector and every movie vector.<br>

cosine_similarity calculates the cosine of the angle between two vectors. It's ideal for text data because it measures orientation rather than magnitude (length of the text).<br>

A score of 1 means the vectors are identical (perfect match).<br>

A score of 0 means the vectors are completely unrelated.<br>

.flatten() converts the result from a 2D array to a simple 1D list, where each index corresponds to a movie ID and the value is its similarity score.<br>

**Step 4: Rank and Select Top Movies**<br>
top_indices = similarity.argsort()[-10:][::-1]<br>
This line finds the indices of the top 10 most similar movies.<br>

argsort() returns the indices that would sort the similarity array in ascending order (from least to most similar).<br>

[-10:] selects the last 10 indices from that sorted list (the 10 highest scores).<br>

[::-1] reverses the list to place the highest similarity score first.<br>

**Step 5: Format and Return Results**<br>
results = movies.iloc[top_indices][["title", "genres", "year", "avg_rating"]]<br>
 ... (genre formatting code) ...<br>
return jsonify(results.to_dict(orient="records"))<br>
The system retrieves the full details of the top 10 movies by their indices. It then cleans up the genres column, converting it from a string representation of a list (e.g., "['Action', 'Drama']") into a readable string ("Action, Drama"). Finally, it converts the results into a JSON response and sends it back to the frontend to be displayed to the user.<br>

## 🔧 API Endpoints

| Endpoint | Method | Purpose | Request Body | Response |
| :--- | :--- | :--- | :--- | :--- |
| `/` | `GET` | Serves the main homepage | None | HTML page (`index.html`) |
| `/recommend` | `POST` | Main recommendation engine | `{"query": "user input text"}` | JSON list of 10 recommended movies |
| `/random` | `GET` | Provides random movies for discovery | None | JSON list of 50 random movies |

##⚙️ Dependencies
**Flask:** Micro web framework for handling HTTP requests and responses.<br>

**Pandas:** Data manipulation library for loading and processing the CSV dataset.<br>

**Scikit-learn:** Machine learning library used for TfidfVectorizer and cosine_similarity.<br>

## 🚀 Running the Application
Ensure all dependencies are installed (pip install flask pandas scikit-learn).<br>

Place your movies_combined.csv file in the same directory as app.py.<br>

Run the script: python app.py.<br>

Open a web browser and navigate to http://localhost:5000.<br>

## 💡 Key Concepts
Content-Based Filtering: Recommends items based on their attributes and a user's explicit preferences (the query), unlike collaborative filtering which relies on user behavior.

TF-IDF (Term Frequency-Inverse Document Frequency): A numerical statistic that reflects the importance of a word to a document in a collection. It is the workhorse of this recommendation engine.

Cosine Similarity: A metric used to measure how similar two documents are, irrespective of their size. It is calculated by the cosine of the angle between two vectors.

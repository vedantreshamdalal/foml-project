import os
import json
import logging
from pathlib import Path
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS

# Local imports
from data_loader import DataLoader
from recommendation_model import MovieRecommender
from config import config


# ---------------------------------------------------------
# Logging setup
# ---------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Flask setup
# ---------------------------------------------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)


# ---------------------------------------------------------
# Movie Recommendation Wrapper Class
# ---------------------------------------------------------
class MovieRecommendationApp:
    def __init__(self, data_dir: Path, env: str = "default"):
        logger.info("Initializing MovieRecommendationApp...")

        cfg_class = config.get(env, config["default"])
        self.cfg = cfg_class()

        self.data_loader = DataLoader(data_dir)
        self.recommender = MovieRecommender(
            n_components=self.cfg.PCA_COMPONENTS,
            n_neighbors=self.cfg.KNN_NEIGHBORS,
        )

        self.initialize()

    def initialize(self):
        logger.info("Loading data...")
        movies, ratings, tags = self.data_loader.load_data()

        logger.info("Creating feature matrix...")
        movie_features = self.data_loader.create_feature_matrix(movies, ratings, tags)

        logger.info("Training recommendation model...")
        self.recommender.train(movie_features)

        logger.info("Model training completed successfully.")

    def get_recommendation(self, movie_id, n_recommendations=5):
        return self.recommender.recommend(movie_id, n_recommendations)

    def get_top_movies(self, n=10):
        df = self.recommender.movie_data
        top = df.nlargest(
            n, "avg_rating"
        )[["movieId", "title", "genres", "avg_rating", "rating_count"]]
        return top.to_dict("records")

    def search_movie(self, query):
        df = self.recommender.movie_data
        results = df[
            df["title"].str.contains(query, case=False, na=False)
        ][["movieId", "title", "genres", "avg_rating"]].head(10)
        return results.to_dict("records")


# ---------------------------------------------------------
# Initialize the recommendation system (runs ONCE)
# ---------------------------------------------------------
logger.info("Starting system initialization...")

try:
    DATA_DIR = Path(os.getenv("DATA_DIR") or Path(__file__).parent)
    ENV = os.getenv("FLASK_ENV", "default")

    recommendation_app = MovieRecommendationApp(DATA_DIR, ENV)
    logger.info("Recommendation system loaded successfully.")

except Exception as e:
    logger.exception("Failed to initialize the recommendation system.")
    recommendation_app = None


# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/api/top-movies")
def top_movies():
    if not recommendation_app:
        return jsonify({"error": "Recommendation system not initialized"}), 500

    n = request.args.get("n", 10, type=int)
    try:
        return jsonify(recommendation_app.get_top_movies(n)), 200
    except Exception as e:
        logger.exception("Error in /api/top-movies")
        return jsonify({"error": str(e)}), 500


@app.route("/api/recommend/<int:movie_id>")
def recommend(movie_id):
    if not recommendation_app:
        return jsonify({"error": "Recommendation system not initialized"}), 500

    n = request.args.get("n", 5, type=int)
    try:
        return jsonify(recommendation_app.get_recommendation(movie_id, n)), 200
    except Exception as e:
        logger.exception(f"Error in /api/recommend/{movie_id}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/search")
def search():
    if not recommendation_app:
        return jsonify({"error": "Recommendation system not initialized"}), 500

    q = request.args.get("q", "", type=str).strip()
    if not q:
        return jsonify({"error": "Query parameter 'q' required"}), 400

    try:
        return jsonify(recommendation_app.search_movie(q)), 200
    except Exception as e:
        logger.exception(f"Error in /api/search?q={q}")
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------
# App Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    debug = config["default"]().DEBUG

    logger.info(f"🚀 Starting Flask server (debug={debug}, port={port})")

    app.run(host="0.0.0.0", port=port, debug=debug)

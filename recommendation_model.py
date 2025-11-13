import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer

class MovieRecommender:
    def __init__(self, n_components=10, n_neighbors=5):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.imputer = SimpleImputer(strategy='mean')
        self.scaler = StandardScaler()
        self.pca = None
        self.knn = NearestNeighbors(metric='euclidean')
        self.movie_data = None
        self.pca_features = None

    def train(self, movie_features: pd.DataFrame):
        self.movie_data = movie_features.copy()

        feature_cols = ['avg_rating', 'rating_count', 'rating_std', 'tag_count']
        for col in feature_cols:
            if col not in self.movie_data.columns:
                self.movie_data[col] = 0.0

        X = self.movie_data[feature_cols].to_numpy(dtype=float)

        # Impute missing values
        X = self.imputer.fit_transform(X)

        # Scale
        X = self.scaler.fit_transform(X)

        n_samples, n_features = X.shape
        n_components = min(self.n_components, n_features, max(1, n_samples - 1))
        self.pca = PCA(n_components=n_components)
        self.pca_features = self.pca.fit_transform(X)

        # Fit KNN (NearestNeighbors doesn't require n_neighbors at init)
        self.knn.fit(self.pca_features)

        print(f"✓ Model trained with {len(self.movie_data)} movies")
        print(f"✓ PCA components used: {n_components}")
        print(f"✓ PCA explained variance ratio (sum): {self.pca.explained_variance_ratio_.sum():.4f}")

    def recommend(self, movie_id: int, n_recommendations: int = 5):
        if self.movie_data is None or self.pca_features is None:
            return {"error": "Model not trained"}

        matches = self.movie_data[self.movie_data['movieId'] == movie_id]
        if matches.empty:
            return {"error": f"Movie ID {movie_id} not found"}

        movie_idx = matches.index[0]

        max_neighbors = min(len(self.movie_data), n_recommendations + 1)
        distances, indices = self.knn.kneighbors(self.pca_features[movie_idx].reshape(1, -1), n_neighbors=max_neighbors)

        recs = []
        # Skip the first if it's the movie itself (distance zero), otherwise include appropriate items
        for idx in indices[0]:
            if idx == movie_idx:
                continue
            info = self.movie_data.iloc[idx]
            recs.append({
                "movieId": int(info['movieId']),
                "title": str(info.get('title', '')),
                "genres": str(info.get('genres', '')),
                "avg_rating": float(info.get('avg_rating', 0.0)),
                "rating_count": int(info.get('rating_count', 0))
            })
            if len(recs) >= n_recommendations:
                break

        return {
            "query_movie": {
                "movieId": int(self.movie_data.iloc[movie_idx]['movieId']),
                "title": str(self.movie_data.iloc[movie_idx].get('title', ''))
            },
            "recommendations": recs
        }

    def batch_recommend(self, movie_ids, n_recommendations=5):
        return [self.recommend(mid, n_recommendations) for mid in movie_ids]
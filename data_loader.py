import pandas  as pd
from pathlib import Path

class DataLoader:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)

    def load_data(self):
        movies = pd.read_csv(self.data_dir / "movies.csv")
        ratings = pd.read_csv(self.data_dir / "ratings.csv")
        tags = pd.read_csv(self.data_dir / "tags.csv") if (self.data_dir / "tags.csv").exists() else pd.DataFrame(columns=['userId','movieId','tag','timestamp'])
        return movies, ratings, tags

    def create_feature_matrix(self, movies, ratings, tags):
        # Ensure movieId types
        movies['movieId'] = movies['movieId'].astype(int)
        ratings['movieId'] = ratings['movieId'].astype(int)
        if 'movieId' in tags.columns:
            tags['movieId'] = tags['movieId'].astype(int)

        # Aggregate ratings per movie
        movie_ratings = ratings.groupby('movieId').rating.agg(['mean', 'count', 'std']).reset_index()
        movie_ratings.columns = ['movieId', 'avg_rating', 'rating_count', 'rating_std']
        movie_ratings['rating_std'] = movie_ratings['rating_std'].fillna(0)

        # Aggregate tags: count distinct tags per movie
        if not tags.empty and 'tag' in tags.columns:
            movie_tags = tags.groupby('movieId').tag.nunique().reset_index()
            movie_tags.columns = ['movieId', 'tag_count']
        else:
            movie_tags = pd.DataFrame(columns=['movieId', 'tag_count'])

        # Merge into movie dataframe
        movie_features = movies.merge(movie_ratings, on='movieId', how='left')
        movie_features = movie_features.merge(movie_tags, on='movieId', how='left')

        # Fill NaN numeric values
        movie_features['avg_rating'] = movie_features['avg_rating'].fillna(0.0)
        movie_features['rating_count'] = movie_features['rating_count'].fillna(0).astype(int)
        movie_features['rating_std'] = movie_features['rating_std'].fillna(0.0)
        movie_features['tag_count'] = movie_features['tag_count'].fillna(0).astype(int)

        # Keep relevant columns
        # Ensure title and genres exist
        if 'title' not in movie_features.columns:
            movie_features['title'] = ''
        if 'genres' not in movie_features.columns:
            movie_features['genres'] = ''

        return movie_features.reset_index(drop=True)
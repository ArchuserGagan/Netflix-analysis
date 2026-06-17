from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Recommender:

    def __init__(self, csv_file):

        csv_path = Path(csv_file)

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Dataset not found:\n{csv_path}"
            )

        print(f"Loading dataset from: {csv_path}")

        self.df = pd.read_csv(csv_path)

        # Fill missing values
        for col in ["title", "listed_in", "description", "cast", "director"]:
            if col in self.df.columns:
                self.df[col] = self.df[col].fillna("")

        # Create text used for similarity
        self.df["combined"] = (
            self.df["listed_in"] + " " +
            self.df["description"] + " " +
            self.df["cast"] + " " +
            self.df["director"]
        )

        self.vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        self.matrix = self.vectorizer.fit_transform(
            self.df["combined"]
        )

        print(f"Loaded {len(self.df)} titles.\n")

    def get_candidates(self, title, n=10):

        title = title.strip().lower()

        # Exact match first
        matches = self.df[
            self.df["title"].str.lower() == title
        ]

        # Fallback to partial match
        if matches.empty:
            matches = self.df[
                self.df["title"].str.lower().str.contains(
                    title,
                    na=False
                )
            ]

        if matches.empty:
            return None

        idx = matches.index[0]

        scores = cosine_similarity(
            self.matrix[idx, :],
            self.matrix
        ).flatten()

        indices = scores.argsort()[::-1][1:n + 1]

        return self.df.iloc[indices][
            ["title", "listed_in", "description"]
        ]
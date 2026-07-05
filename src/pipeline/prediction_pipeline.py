import os
import ast
import re
import sys

import pandas as pd

from src.exception import CustomException
from src.utils import load_object

def parse_list(x):

    if pd.isna(x):
        return []

    if isinstance(x, list):
        return x

    x = str(x).strip()

    try:
        value = ast.literal_eval(x)

        if isinstance(value, list):
            return [str(i).strip() for i in value]

    except:
        pass

    return [i.strip() for i in x.split(",") if i.strip()]

def clean_label(label):

    label = str(label)

    label = re.sub(r'[\[\]\'"]', '', label)
    label = re.sub(r'[^A-Za-z0-9]+', '_', label)
    label = re.sub(r'_+', '_', label)

    return label.strip("_")

class PredictionPipeline:

    def __init__(self):

        self.model = load_object("artifacts/model.pkl")

        self.scaler = load_object("artifacts/preprocessor.pkl")

        self.label_encoder = load_object(
            "artifacts/label_encoder.pkl"
        )

        self.frequency_maps = load_object(
            "artifacts/frequency_maps.pkl"
        )

        self.genres_mlb = load_object(
            "artifacts/genres_mlb.pkl"
        )

        self.categories_mlb = load_object(
            "artifacts/categories_mlb.pkl"
        )
        self.feature_columns = load_object(
            "artifacts/feature_columns.pkl"
        ) 
        print("Loading model...")
        self.model = load_object("artifacts/model.pkl")
        print("✓ model")

        print("Loading scaler...")
        self.scaler = load_object("artifacts/preprocessor.pkl")
        print("✓ scaler")

        print("Loading label encoder...")
        self.label_encoder = load_object("artifacts/label_encoder.pkl")
        print("✓ label encoder")

        print("Loading frequency maps...")
        self.frequency_maps = load_object("artifacts/frequency_maps.pkl")
        print("✓ frequency maps")

        print("Loading genres mlb...")
        self.genres_mlb = load_object("artifacts/genres_mlb.pkl")
        print("✓ genres mlb")

        print("Loading categories mlb...")
        self.categories_mlb = load_object("artifacts/categories_mlb.pkl")
        print("✓ categories mlb")

        print("Loading feature columns...")
        self.feature_columns = load_object("artifacts/feature_columns.pkl")
        print("✓ feature columns")

    def predict(self, features):

        try:

            df = features.copy()

            # ---------------- Release Date ----------------
            df["release_date"] = pd.to_datetime(
                df["release_date"],
                errors="coerce"
            )

            df["release_year"] = df["release_date"].dt.year
            df["release_month"] = df["release_date"].dt.month
            df["release_dayofweek"] = df["release_date"].dt.dayofweek

            df.drop(columns=["release_date"], inplace=True)

            # ---------------- Supported Languages ----------------
            df["supported_languages"] = (
                df["supported_languages"]
                .fillna("")
                .apply(lambda x: len(str(x).split(",")) if x != "" else 0)
            )

            # ---------------- Full Audio Languages ----------------
            df["full_audio_languages"] = (
                df["full_audio_languages"]
                .fillna("")
                .apply(lambda x: len(str(x).split(",")) if x != "" else 0)
            )

            # ---------------- Frequency Encoding ----------------
            for column, freq_map in self.frequency_maps.items():

                df[column] = df[column].map(freq_map).fillna(0)

            # ---------------- Genres ----------------
            genre_lists = df["genres"].apply(parse_list)

            genre_encoded = pd.DataFrame(
                self.genres_mlb.transform(genre_lists),
                columns=[
                    f"genres_{clean_label(c)}"
                    for c in self.genres_mlb.classes_
                ],
                index=df.index
            )

            df = pd.concat(
                [df.drop(columns=["genres"]), genre_encoded],
                axis=1
            )

            # ---------------- Categories ----------------
            category_lists = df["categories"].apply(parse_list)

            category_encoded = pd.DataFrame(
                self.categories_mlb.transform(category_lists),
                columns=[
                    f"categories_{clean_label(c)}"
                    for c in self.categories_mlb.classes_
                ],
                index=df.index
            )

            df = pd.concat(
                [df.drop(columns=["categories"]), category_encoded],
                axis=1
            )

            # ---------------- Arrange Columns ----------------
            df = df.reindex(
                columns=self.feature_columns,
                fill_value=0
            )

            # ---------------- Scaling ----------------
            scaled_data = self.scaler.transform(df)

            prediction = self.model.predict(scaled_data)

            prediction = self.label_encoder.inverse_transform(prediction)

            return prediction[0]

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise
class CustomData:

    def __init__(
        self,
        release_date,
        required_age,
        price,
        dlc_count,
        windows,
        mac,
        linux,
        achievements,
        supported_languages,
        full_audio_languages,
        developers,
        publishers,
        categories,
        genres
    ):

        self.release_date = release_date
        self.required_age = required_age
        self.price = price
        self.dlc_count = dlc_count
        self.windows = windows
        self.mac = mac
        self.linux = linux
        self.achievements = achievements
        self.supported_languages = supported_languages
        self.full_audio_languages = full_audio_languages
        self.developers = developers
        self.publishers = publishers
        self.categories = categories
        self.genres = genres

    def get_data_as_dataframe(self):

        data = {

            "release_date":[self.release_date],
            "required_age":[self.required_age],
            "price":[self.price],
            "dlc_count":[self.dlc_count],
            "windows":[self.windows],
            "mac":[self.mac],
            "linux":[self.linux],
            "achievements":[self.achievements],
            "supported_languages":[self.supported_languages],
            "full_audio_languages":[self.full_audio_languages],
            "developers":[self.developers],
            "publishers":[self.publishers],
            "categories":[self.categories],
            "genres":[self.genres]
        }

        return pd.DataFrame(data)
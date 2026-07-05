import os

ARTIFACTS_DIR = "artifacts"

DATA_DIR = "data"
DATA_FILE_NAME = "games.xls"

RAW_FILE_NAME = "raw.csv"
TRAIN_FILE_NAME = "train.csv"
TEST_FILE_NAME = "test.csv"

TRAIN_TEST_SPLIT_RATIO = 0.2
RANDOM_STATE = 42

STATUS_FILE = "status.txt"

REQUIRED_COLUMNS = [
    "release_date",
    "required_age",
    "price",
    "dlc_count",
    "windows",
    "mac",
    "linux",
    "metacritic_score",
    "achievements",
    "supported_languages",
    "full_audio_languages",
    "packages",
    "developers",
    "publishers",
    "categories",
    "genres",
    "discount",
    "tags",
    "estimated_owners"
]

PREPROCESSOR_FILE_NAME = "preprocessor.pkl"

LABEL_ENCODER_FILE_NAME = "label_encoder.pkl"

FREQUENCY_MAP_FILE_NAME = "frequency_maps.pkl"

GENRES_MLB_FILE_NAME = "genres_mlb.pkl"

CATEGORIES_MLB_FILE_NAME = "categories_mlb.pkl"

FEATURE_COLUMNS_FILE_NAME = "feature_columns.pkl"

MODEL_FILE_NAME = "model.pkl"
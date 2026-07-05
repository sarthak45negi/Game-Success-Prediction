import os
import sys
import ast
import re

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.logger import logging
from src.exception import CustomException
from src.entity.config_entity import DataTransformationConfig
from src.utils import save_object
from sklearn.preprocessing import MultiLabelBinarizer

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
    

class DataTransformation:

    def __init__(self, config: DataTransformationConfig):
        self.config = config
    

    def get_data_transformer_object(self):

        try:
            logging.info("Creating preprocessing object")

            preprocessing_obj = Pipeline(
                steps=[
                    ("scaler", StandardScaler())
                ]
            )

            return preprocessing_obj

        except Exception as e:
            raise CustomException(e, sys)
    
    def initiate_data_transformation(self,train_path,test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Train and Test data loaded successfully.")
            owner_mapping = {
                "0 - 0": "Flop",
                "0 - 20000": "Flop",
                "5000 - 10000": "Flop",

                "20000 - 50000": "Average",
                "50000 - 100000": "Average",
                "100000 - 200000": "Average",

                "200000 - 500000": "Hit",
                "500000 - 1000000": "Hit",
                "1000000 - 2000000": "Hit",
                "2000000 - 5000000": "Hit",
                "5000000 - 10000000": "Hit",
                "10000000 - 20000000": "Hit",
                "20000000 - 50000000": "Hit",
                "50000000 - 100000000": "Hit",
                "100000000 - 200000000": "Hit",
                "200000000 - 500000000": "Hit",
            }

            train_df["Success"] = train_df["estimated_owners"].map(owner_mapping)
            test_df["Success"] = test_df["estimated_owners"].map(owner_mapping)

            print(train_df["Success"].value_counts())
            print(train_df["Success"].value_counts(normalize=True))
            
            target_column_name = "Success"
            
            input_feature_train_df = train_df.drop(
                columns=[target_column_name],
            )

            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(
                columns=[target_column_name],
            )

            target_feature_test_df = test_df[target_column_name]
            drop_columns = [
                        "appid",
                        "name",
                        "header_image",
                        "website",
                        "support_url",
                        "support_email",
                        "metacritic_url",
                        "screenshots",
                        "movies",
                        "notes",
                        "detailed_description",
                        "about_the_game",
                        "short_description",
                        "reviews",
                        "estimated_owners",
                        "recommendations",
                        "positive",
                        "negative",
                        "user_score",
                        "score_rank",
                        "peak_ccu",
                        "average_playtime_forever",
                        "average_playtime_2weeks",
                        "median_playtime_forever",
                        "median_playtime_2weeks",
                        "num_reviews_total",
                        "num_reviews_recent",
                        "pct_pos_total",
                        "pct_pos_recent",
                        "metacritic_score",
                        "discount",
                        "tags",
                        "packages"
                        ]

            input_feature_train_df.drop(columns=drop_columns, inplace=True)
            input_feature_test_df.drop(columns=drop_columns, inplace=True)
            input_feature_train_df = self.preprocess_release_date(input_feature_train_df)
            input_feature_test_df = self.preprocess_release_date(input_feature_test_df)

            input_feature_train_df = self.preprocess_supported_languages(input_feature_train_df)
            input_feature_test_df = self.preprocess_supported_languages(input_feature_test_df)

            input_feature_train_df = self.preprocess_full_audio_languages(input_feature_train_df)
            input_feature_test_df = self.preprocess_full_audio_languages(input_feature_test_df)

            input_feature_train_df, input_feature_test_df = (
                self.frequency_encode_columns(
                    input_feature_train_df,
                    input_feature_test_df
                )
            )

            input_feature_train_df, input_feature_test_df = (
                self.multilabel_encode(
                    input_feature_train_df,
                    input_feature_test_df,
                    "genres"
                )
            )

            input_feature_train_df, input_feature_test_df = (
                self.multilabel_encode(
                    input_feature_train_df,
                    input_feature_test_df,
                    "categories"
                )
            )
            save_object(
                file_path=self.config.feature_columns_file_path,
                obj=list(input_feature_train_df.columns)
            )            
            logging.info("Applying StandardScaler")

            preprocessing_obj = self.get_data_transformer_object()

            input_feature_train_arr = preprocessing_obj.fit_transform(
                input_feature_train_df
            )

            input_feature_test_arr = preprocessing_obj.transform(
                input_feature_test_df
            )
            save_object(
                file_path=self.config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            logging.info("Preprocessor object saved.")

            train_arr = np.c_[
                input_feature_train_arr,
                np.array(target_feature_train_df)
            ]

            test_arr = np.c_[
                input_feature_test_arr,
                np.array(target_feature_test_df)
            ]
            logging.info("Data Transformation Completed Successfully")

            return (
                train_arr,
                test_arr,
                self.config.preprocessor_obj_file_path
            )
        except Exception as e:
            raise CustomException(e, sys)

    def preprocess_release_date(self, df):

        df["release_date"] = pd.to_datetime(
            df["release_date"],
            errors="coerce"
        )

        df["release_year"] = df["release_date"].dt.year
        df["release_month"] = df["release_date"].dt.month
        df["release_dayofweek"] = df["release_date"].dt.dayofweek

        df.drop(columns=["release_date"], inplace=True)

        return df

    def preprocess_supported_languages(self, df):

        df["supported_languages"] = (
            df["supported_languages"]
            .fillna("")
            .apply(lambda x: len(str(x).split(",")) if x != "" else 0)
        )

        return df


    def frequency_encode_columns(self, train_df, test_df):

        frequency_columns = [
            "developers",
            "publishers"
        ]

        frequency_maps = {}

        for column in frequency_columns:

            freq_map = train_df[column].value_counts(normalize=True)

            frequency_maps[column] = freq_map.to_dict()

            train_df[column] = train_df[column].map(freq_map)

            test_df[column] = test_df[column].map(freq_map).fillna(0)

        save_object(
            self.config.frequency_map_file_path,
            frequency_maps
        )

        return train_df, test_df
                
    def preprocess_full_audio_languages(self, df):

        df["full_audio_languages"] = (
            df["full_audio_languages"]
            .fillna("")
            .apply(lambda x: len(str(x).split(",")) if x != "" else 0)
        )

        return df
   

    def multilabel_encode(self, train_df, test_df, column):

        mlb = MultiLabelBinarizer()

        train_lists = train_df[column].apply(parse_list)
        test_lists = test_df[column].apply(parse_list)

        train_encoded = pd.DataFrame(
            mlb.fit_transform(train_lists),
            columns=[f"{column}_{clean_label(c)}" for c in mlb.classes_],
            index=train_df.index
        )

        test_encoded = pd.DataFrame(
            mlb.transform(test_lists),
            columns=[f"{column}_{clean_label(c)}" for c in mlb.classes_],
            index=test_df.index
        )

        train_encoded = train_encoded.loc[
            :, ~train_encoded.columns.duplicated()
        ]

        test_encoded = test_encoded.loc[
            :, ~test_encoded.columns.duplicated()
        ]

        train_df = pd.concat(
            [train_df.drop(columns=[column]), train_encoded],
            axis=1
        )

        test_df = pd.concat(
            [test_df.drop(columns=[column]), test_encoded],
            axis=1
        )

        # Save fitted encoder
        if column == "genres":
            save_object(
                self.config.genres_mlb_file_path,
                mlb
            )

        elif column == "categories":
            save_object(
                self.config.categories_mlb_file_path,
                mlb
            )

        return train_df, test_df
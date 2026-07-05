import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.logger import logging
from src.exception import CustomException

from src.entity.config_entity import DataIngestionConfig
from src.config.constants import TRAIN_TEST_SPLIT_RATIO, RANDOM_STATE


class DataIngestion:

    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def initiate_data_ingestion(self):

        logging.info("Entered Data Ingestion Component")

        try:

            logging.info("Reading dataset")

            df = pd.read_csv(
                self.config.source_data_path,
                engine="python",
                on_bad_lines="skip"
            )

            logging.info(f"Dataset loaded successfully")
            logging.info(f"Dataset Shape : {df.shape}")

            os.makedirs(
                os.path.dirname(self.config.raw_data_path),
                exist_ok=True
            )

            df.to_csv(
                self.config.raw_data_path,
                index=False,
                header=True
            )

            logging.info("Raw dataset saved")

            train_set, test_set = train_test_split(
                df,
                test_size=TRAIN_TEST_SPLIT_RATIO,
                random_state=RANDOM_STATE
            )

            train_set.to_csv(
                self.config.train_data_path,
                index=False,
                header=True
            )

            test_set.to_csv(
                self.config.test_data_path,
                index=False,
                header=True
            )

            logging.info("Train dataset saved")
            logging.info("Test dataset saved")
            logging.info("Data Ingestion Completed Successfully")

            return (
                self.config.train_data_path,
                self.config.test_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)
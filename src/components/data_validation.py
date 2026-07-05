import os
import sys

import pandas as pd

from src.logger import logging
from src.exception import CustomException
from src.entity.config_entity import DataValidationConfig


class DataValidation:

    def __init__(self, config: DataValidationConfig):
        self.config = config

    def validate_all_columns(self) -> bool:

        try:
            validation_status = True

            logging.info("Starting Data Validation")

            # Check train file
            if not os.path.exists(self.config.train_data_path):
                raise FileNotFoundError(
                    f"{self.config.train_data_path} not found."
                )

            # Check test file
            if not os.path.exists(self.config.test_data_path):
                raise FileNotFoundError(
                    f"{self.config.test_data_path} not found."
                )

            # Read datasets
            train_df = pd.read_csv(self.config.train_data_path)
            test_df = pd.read_csv(self.config.test_data_path)

            # Check empty dataset
            if train_df.empty or test_df.empty:
                validation_status = False
                logging.info("Dataset is empty.")

            # Check required columns
            for column in self.config.required_columns:

                if column not in train_df.columns:
                    logging.info(f"Missing column in train data : {column}")
                    validation_status = False

                if column not in test_df.columns:
                    logging.info(f"Missing column in test data : {column}")
                    validation_status = False

            # Log dataset information
            logging.info(f"Train Shape : {train_df.shape}")
            logging.info(f"Test Shape : {test_df.shape}")

            logging.info(
                f"Train Duplicate Rows : {train_df.duplicated().sum()}"
            )

            logging.info(
                f"Test Duplicate Rows : {test_df.duplicated().sum()}"
            )

            logging.info(
                f"Train Missing Values : {train_df.isnull().sum().sum()}"
            )

            logging.info(
                f"Test Missing Values : {test_df.isnull().sum().sum()}"
            )

            # Save validation status
            with open(self.config.status_file, "w") as f:
                f.write(f"Validation Status : {validation_status}")

            logging.info(
                f"Validation Completed with status : {validation_status}"
            )
            return validation_status

        except Exception as e:
            raise CustomException(e, sys)
import os
import sys

from src.exception import CustomException

from src.config.constants import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DATA_FILE_NAME,
    RAW_FILE_NAME,
    TRAIN_FILE_NAME,
    TEST_FILE_NAME,
    STATUS_FILE,
    REQUIRED_COLUMNS,
    PREPROCESSOR_FILE_NAME,
    LABEL_ENCODER_FILE_NAME,
    FREQUENCY_MAP_FILE_NAME,
    GENRES_MLB_FILE_NAME,
    CATEGORIES_MLB_FILE_NAME,
    FEATURE_COLUMNS_FILE_NAME,
    MODEL_FILE_NAME
)

from src.entity.config_entity import DataIngestionConfig , DataValidationConfig , DataTransformationConfig ,ModelTrainerConfig


class ConfigurationManager:

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        try:
            data_ingestion_config = DataIngestionConfig(
                source_data_path=os.path.join(
                    DATA_DIR,
                    DATA_FILE_NAME
                ),

                raw_data_path=os.path.join(
                    ARTIFACTS_DIR,
                    RAW_FILE_NAME
                ),

                train_data_path=os.path.join(
                    ARTIFACTS_DIR,
                    TRAIN_FILE_NAME
                ),

                test_data_path=os.path.join(
                    ARTIFACTS_DIR,
                    TEST_FILE_NAME
                )
            )

            return data_ingestion_config

        except Exception as e:
            raise CustomException(e, sys)
    

    def get_data_validation_config(self):

        data_validation_config = DataValidationConfig(

            status_file=os.path.join(
                ARTIFACTS_DIR,
                STATUS_FILE
            ),

            train_data_path=os.path.join(
                ARTIFACTS_DIR,
                TRAIN_FILE_NAME
            ),

            test_data_path=os.path.join(
                ARTIFACTS_DIR,
                TEST_FILE_NAME
            ),

            required_columns=REQUIRED_COLUMNS

        )

        return data_validation_config

    def get_data_transformation_config(self):

        config = DataTransformationConfig(

            preprocessor_obj_file_path=os.path.join(
                ARTIFACTS_DIR,
                PREPROCESSOR_FILE_NAME
            ),

            frequency_map_file_path=os.path.join(
                ARTIFACTS_DIR,
                FREQUENCY_MAP_FILE_NAME
            ),

            genres_mlb_file_path=os.path.join(
                ARTIFACTS_DIR,
                GENRES_MLB_FILE_NAME
            ),

            categories_mlb_file_path=os.path.join(
                ARTIFACTS_DIR,
                CATEGORIES_MLB_FILE_NAME
            ),

            feature_columns_file_path=os.path.join(
                ARTIFACTS_DIR,
                FEATURE_COLUMNS_FILE_NAME
            )
        )

        return config
    
    def get_model_trainer_config(self):

        model_trainer_config = ModelTrainerConfig(

            trained_model_file_path=os.path.join(
                ARTIFACTS_DIR,
                MODEL_FILE_NAME
            ),

            label_encoder_file_path=os.path.join(
                ARTIFACTS_DIR,
                LABEL_ENCODER_FILE_NAME
            )

        )

        return model_trainer_config
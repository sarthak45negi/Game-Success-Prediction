import sys
from src.logger import logging

from src.config.configuration import ConfigurationManager

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException

class TrainingPipeline:

    def start_training_pipeline(self):
        try:
            logging.info("=" * 50)
            logging.info("Training Pipeline Started")
            logging.info("=" * 50)

            config = ConfigurationManager()

            logging.info("Data Ingestion started")
            data_ingestion_config = config.get_data_ingestion_config()

            data_ingestion = DataIngestion(data_ingestion_config)

            train_path, test_path = (
                data_ingestion.initiate_data_ingestion()
            )
            logging.info("Data ingestion completed")
            logging.info("Data Validation started")
            data_validation_config = (
                config.get_data_validation_config()
            )

            data_validation = DataValidation(
                data_validation_config
            )

            validation_status = (
                data_validation.validate_all_columns()
            )

            if validation_status:

                logging.info("Data Validation Passed")
                data_transformation_config = (
                    config.get_data_transformation_config()
                )

                data_transformation = DataTransformation(
                    data_transformation_config
                )

                train_arr, test_arr, _ = (
                    data_transformation.initiate_data_transformation(
                        train_path,
                        test_path
                    )
                )
                model_trainer_config = (
                    config.get_model_trainer_config()
                )

                model_trainer = ModelTrainer(
                    model_trainer_config
                )

                accuracy = (
                    model_trainer.initiate_model_trainer(
                        train_arr,
                        test_arr
                    )
                )

                logging.info(f"Final Accuracy : {accuracy:.4f}")
                logging.info("Model training completed")

            else:
                logging.info("Data Validation Failed")

            
            logging.info("Training Pipeline Finished")

        except Exception as e:
            raise CustomException(e, sys) 
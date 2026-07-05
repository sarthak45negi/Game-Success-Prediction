from dataclasses import dataclass

@dataclass
class DataIngestionConfig:
    source_data_path: str
    raw_data_path: str
    train_data_path: str
    test_data_path: str

@dataclass
class DataValidationConfig:
    status_file: str
    train_data_path: str
    test_data_path: str
    required_columns: list

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str
    frequency_map_file_path: str
    genres_mlb_file_path: str
    categories_mlb_file_path: str
    feature_columns_file_path: str

@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str
    label_encoder_file_path: str


@dataclass
class ModelEvaluationConfig:
    metrics_file_path: str
    confusion_matrix_path: str
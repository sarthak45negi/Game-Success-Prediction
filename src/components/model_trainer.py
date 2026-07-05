import sys
from sklearn.preprocessing import LabelEncoder
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score
from src.logger import logging
from src.exception import CustomException
from src.entity.config_entity import ModelTrainerConfig
from src.utils import (
    evaluate_models,
    tune_model,
    save_model_report,
    save_object
)

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)

from xgboost import XGBClassifier

class ModelTrainer:

    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def initiate_model_trainer(self, train_arr, test_arr):

        try:

            logging.info("Splitting training and testing data")

            X_train = train_arr[:, :-1]
            y_train = train_arr[:, -1]

            X_test = test_arr[:, :-1]
            y_test = test_arr[:, -1]
            label_encoder = LabelEncoder()

            y_train = label_encoder.fit_transform(y_train)
            y_test = label_encoder.transform(y_test)
            save_object(
                self.config.label_encoder_file_path,
                label_encoder
            )
            logging.info("Training multiple Models")
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),

                "Decision Tree": DecisionTreeClassifier(
                    random_state=42
                ),

                "Random Forest": RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced"
                ),

                "Extra Trees": ExtraTreesClassifier(
                    random_state=42
                ),

                "Gradient Boosting": GradientBoostingClassifier(
                    random_state=42
                ),

                "AdaBoost": AdaBoostClassifier(
                    random_state=42
                ),

                "XGBoost": XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=42
                ),

                "CatBoost": CatBoostClassifier(
                    random_state=42,
                    verbose=False
                )
            }
            params = {
                "Random Forest": {
                    "n_estimators": [100, 200, 300],
                    "max_depth": [10, 20, None],
                    "min_samples_split": [2, 5]
                },

                "CatBoost": {
                    "depth": [4, 6, 8],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "iterations": [200, 500]
                },

                "XGBoost": {
                    "max_depth": [4, 6, 8],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "n_estimators": [200, 300]
                }
            }            
           
            model_report = evaluate_models(
                X_train,
                y_train,
                X_test,
                y_test,
                models
            )

            best_model_name = max(model_report, key=model_report.get)
            best_model_score = model_report[best_model_name]

            best_model = models[best_model_name]
            save_model_report(
                model_report,
                "artifacts/model_report.json"
            )            

            if best_model_name in params:

                best_model, best_params, cv_score = tune_model(
                    best_model,
                    params[best_model_name],
                    X_train,
                    y_train
                )

                logging.info(f"Best Parameters : {best_params}")
                logging.info(f"Cross Validation Score : {cv_score}")

                y_pred = best_model.predict(X_test)
                best_model_score = accuracy_score(y_test, y_pred)
                


            else:

                best_model.fit(X_train, y_train)

                y_pred = best_model.predict(X_test)
                best_model_score = accuracy_score(y_test, y_pred)
            
            logging.info(f"Model Report : {model_report}")
            logging.info(f"Best Model : {best_model_name}")
            logging.info(f"Best Model Accuracy : {best_model_score}")

            if best_model_score < 0.60:
                    raise CustomException("No suitable model found.", sys)

          
            save_object(
                file_path=self.config.trained_model_file_path,
                obj=best_model
            )
            logging.info("Model saved successfully")
            best_model_details = {
                "Best Model": best_model_name,
                "Best Accuracy": best_model_score
            }

            if best_model_name in params:
                best_model_details["Best Parameters"] = best_params
                best_model_details["Cross Validation Score"] = cv_score

            save_model_report(
                best_model_details,
                "artifacts/best_model.json"
            )
            return best_model_score

        except Exception as e:
            raise CustomException(e, sys)
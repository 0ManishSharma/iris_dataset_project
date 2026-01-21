import os
import pickle
from src.iris_project.exception import CustomException
import sys
import pandas as pd

class FlowerPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.load_artifacts()

    def load_artifacts(self):
        try:
            artifacts_path = 'artifacts'
            with open(os.path.join(artifacts_path, 'model.pkl'), 'rb') as f:
                self.model = pickle.load(f)

            with open(os.path.join(artifacts_path, 'preprocessor.pkl'), 'rb') as f:
                self.preprocessor = pickle.load(f)

        except Exception as e:
            raise CustomException(e, sys)

    def preprocess_features(self, features):
        data = pd.DataFrame([features])

        data['petal_total_area'] = data['petal_length'] * data['petal_width']
        data['sepal_total_area'] = data['sepal_length'] * data['sepal_width']
        data['sepal_petal_ratio'] = data['petal_length'] / data['sepal_length']

        return data

    def prediction(self, features):   # ✅ INSIDE class
        try:
            X = self.preprocess_features(features)
            X_transformed = self.preprocessor.transform(X)

            pred = self.model.predict(X_transformed)[0]

            target_map = {
                0: "setosa",
                1: "versicolor",
                2: "virginica"
            }

            return target_map[int(pred)]

        except Exception as e:
            raise CustomException(e, sys)

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from dataclasses import dataclass
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score
from src.iris_project.logger import logging
from src.iris_project.exception import CustomException
from src.iris_project.utils import save_object,evaluate_model
import os

@dataclass
class ModelTrainerConfig:
    model_config_path=os.path.join('artifacts','model.pkl')
class ModelTrainer:
    def __init__(self):
        self.model_config_obj = ModelTrainerConfig()
    def initiate_model_trainer(self,train_arr,test_arr,preprocessor_path):
        
        logging.info('Divide the train and test data for training')
        
        X_train = train_arr[:,:-1]
        y_train = train_arr[:,-1]
        X_test = test_arr[:,:-1]
        y_test = test_arr[:,-1]
        
        models = {
            'LogisticRegression':LogisticRegression(
                        solver="lbfgs",
                        multi_class="multinomial",
                        max_iter=1000
                        ),

            'DecisionTree':DecisionTreeClassifier(random_state=42),
            'RandomForest':RandomForestClassifier(random_state=42),
            'GradientBoosting':GradientBoostingClassifier(random_state=42),
            'SVC':SVC(random_state=42,probability=True)
        }       

        model_report = evaluate_model(X_train,y_train,X_test,y_test,models)
        # find best model
        
        model_report = evaluate_model(X_train, y_train, X_test, y_test, models)

        best_model_score = max(model_report.values())
        best_model_name = max(model_report, key=model_report.get)

        # ✅ THIS IS THE FIX
        best_model = models[best_model_name]

        
        param_grids = {
                'RandomForest': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 5, 7, 10],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                },
                'GradientBoosting': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 4, 5],
                    'subsample': [0.8, 0.9, 1.0]
                },
                'LogisticRegression': {
                    'C': [0.1, 1, 10, 100]
                },

                'SVC': {
                    'C': [0.1, 1, 10],
                    'kernel': ['linear', 'rbf'],
                    'gamma': ['scale', 'auto']
                },
                'DecisionTree': {
                    'max_depth': [3, 5, 7, 10],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            }
        param_grid =param_grids.get(best_model_name,{})
        
        random_search = RandomizedSearchCV(
            best_model,param_grid,cv=5,
            n_iter=20,scoring='accuracy',
            n_jobs=-1,random_state=42
        )
        random_search.fit(X_train, y_train)
        best_model_tuned = random_search.best_estimator_
        
        y_test_pred = best_model_tuned.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        logging.info(f"Tuned model test accuracy: {test_accuracy}")
        logging.info(f"Best params: {random_search.best_params_}")
        
        save_object(
                file_path=self.model_config_obj.model_config_path,
                obj={
                    'model': best_model_tuned,
                    'preprocessor_path': preprocessor_path,
                    'model_name': best_model_name
                }
            )
            
        return (
                {
                    "model_path": self.model_config_obj.model_config_path,
                    "model_name": best_model_name
                },
                test_accuracy
                )
  
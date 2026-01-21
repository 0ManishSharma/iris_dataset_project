import numpy as np
from src.iris_project.components.data_ingestion import DataIngestion
from src.iris_project.components.data_transformation import DataTransformation
from src.iris_project.components.model_tranier import ModelTrainer
from src.iris_project.exception import CustomException
import sys
if __name__== '__main__':
    try:
        data_ingestion = DataIngestion()
        train_path,test_path = data_ingestion.initiate_data_ingestion()
        data_transformation = DataTransformation()
        train_arr,test_arr,prepocessor_path=data_transformation.initiate_data_transformer(train_path,test_path)
        model_trainer =ModelTrainer()
        model_bundle,model_accuracy=model_trainer.initiate_model_trainer(train_arr,test_arr,prepocessor_path)
        print(f'Best Model:{model_bundle["model_name"]}')
        print(f'Model accuracy ={model_accuracy}')
    except Exception as e:
        raise CustomException(e,sys)
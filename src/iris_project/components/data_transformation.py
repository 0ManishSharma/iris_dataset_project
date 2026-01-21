from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import sys
import os
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder,LabelEncoder
import pandas as pd
import numpy as np
from src.iris_project.utils import save_object

@dataclass
class DataTransformationConfig:
    transformation_path_config=os.path.join('artifacts','preprocessor.pkl')
class DataTransformation:
    def __init__(self):
        self.preprocessor_obj_config=DataTransformationConfig()
    def get_transformation_obj(self):
        numerical_columns=['sepal_length',
                            'sepal_width',
                            'petal_length',
                            'petal_width',
                            'petal_total_area',
                            'sepal_total_area',
                            'sepal_petal_ratio']
        categorical_columns=[]
        
        num_pipeline = Pipeline(steps=[
            ('scaler',StandardScaler())
        ])
        cate_pipeline = Pipeline(steps=[
            ('one',OneHotEncoder())
        ])
        preprocessor = ColumnTransformer([
            ('num',num_pipeline,numerical_columns),
            ('cate',cate_pipeline,categorical_columns)
        ])
        return preprocessor
    def initiate_data_transformer(self,train_path,test_path):
        train_df = pd.read_csv(train_path)
        test_df =pd.read_csv(test_path)
        
        for df in [train_df,test_df]:
            
            df['petal_total_area'] = df['petal_length'] * df ['petal_width']
            
            df['sepal_total_area'] = df['sepal_length'] * df['sepal_width']
            
            df['sepal_petal_ratio'] = df['petal_length'] / df['sepal_length']
        
        target_column_name = 'species'
        
        le =LabelEncoder()
        train_df[target_column_name]=le.fit_transform(train_df[target_column_name])
        test_df[target_column_name]=le.transform(test_df[target_column_name])
        
        preprocessor_obj = self.get_transformation_obj()
        
        X_train = train_df.drop(columns=[target_column_name])
        y_train = train_df[target_column_name]
        
        X_test = test_df.drop(columns=[target_column_name])
        y_test = test_df[target_column_name]
        
        X_train_df = preprocessor_obj.fit_transform(X_train)
        X_test_df = preprocessor_obj.transform(X_test)
        
        train_arr = np.c_[
            X_train_df,np.array(y_train)
            
        ]
        test_arr = np.c_[
            X_test_df,np.array(y_test)
        ]
        save_object(
            file_path = self.preprocessor_obj_config.transformation_path_config,
            obj=preprocessor_obj
            
        )
        return (
            train_arr,
            test_arr,
            self.preprocessor_obj_config.transformation_path_config
        )
        
        
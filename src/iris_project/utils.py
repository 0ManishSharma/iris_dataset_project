import numpy as np
import pymysql
from dotenv import load_dotenv
import os
import pandas as pd
import pickle
from sklearn.metrics import accuracy_score
load_dotenv()

host  = os.getenv('host')
user = os.getenv('user')
password = os.getenv('password')
db = os.getenv('database')


def read_sql_data():
    mydb = pymysql.connect(
        host=host,
        user=user,
        password=password,
        db=db
    )
    df=pd.read_sql_query('Select * from iris_dataset',mydb)
    print(df.head())
    return df
# def save_object(file_path,obj):
#     dir_path = os.path.join(file_path)
#     os.makedirs(dir_path,exist_ok=True)
    
#     with open(file_path,'wb') as file_obj:
#         pickle.dump(obj,file_obj)
def save_object(file_path, obj):
    # ✅ Get directory path only
    dir_path = os.path.dirname(file_path)

    # ✅ Create directory if it does not exist
    os.makedirs(dir_path, exist_ok=True)

    with open(file_path, "wb") as file_obj:
        pickle.dump(obj, file_obj)
def evaluate_model(X_train,y_train,X_test,y_test,models):
    report={}
    for model_name,model in models.items():
        model.fit(X_train,y_train)
        y_pred = model.predict(X_test)
        test_model_score = accuracy_score(y_test,y_pred)
        report[model_name] = test_model_score
    return report
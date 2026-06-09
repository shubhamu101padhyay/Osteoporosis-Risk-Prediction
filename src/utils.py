import os
import sys
import pickle
from src.logger import logging
from src.exception import CustomException
from sklearn.metrics import accuracy_score


def save_object(file_path, obj):
    try:
        file_path = file_path.replace("\\", "/")
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        
        with open(file_path, 'wb') as file_obj:
            pickle.dump(obj, file_obj)
            
    except Exception as e:
        raise CustomException(e, sys)
    
def evaluate_models(X_train, y_train, X_test, y_test, models):
    try:
        report = {}
        for model_name, model in models.items():
            model.fit(X_train, y_train)
            y_test_pred = model.predict(X_test)
            test_model_score = accuracy_score(y_test, y_test_pred)
            
            report[model_name] = test_model_score
        return report
    except Exception as e:
        raise CustomException(e, sys)
        
def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
            
    except Exception as e:
        raise CustomException(e, sys)
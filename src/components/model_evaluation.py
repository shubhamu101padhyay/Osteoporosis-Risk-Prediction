import os
import sys
import pickle
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from src.exception import CustomException
from src.logger import logging

class ModelEvaluation:
    def __init__(self):
        pass

    def initiate_model_evaluate(self,test_array):
        try:
            logging.info('Model Evaluation process started')
            X_test,y_test= test_array[:,:-1],test_array[:,-1]
            model_path=os.path.join('artifacts','model.pkl')

            with open(model_path,'rb') as file_obj:
                model=pickle.load(file_obj)

            prediction=model.predict(X_test)

            accuracy=accuracy_score(y_test,prediction)
            matrix=confusion_matrix(y_test,prediction)
            report=classification_report(y_test,prediction)

            print("\n================ MODEL EVALUATION REPORT ================")
            print(f"🎯 Final Test Accuracy: {accuracy:.4f}")
            print("\n📊 Confusion Matrix:")
            print(matrix)
            print("\n📋 Detailed Classification Report:")
            print(report)
            print("=========================================================\n")
            
            logging.info("Model evaluation successfully complete ho gaya")
            return accuracy
            
        except Exception as e:
            raise CustomException(e, sys)

import os
import sys
import pickle
import shap
from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logging

@dataclass
class ModelExplainerConfig:
    explainer_plot_path = os.path.join("artifacts", "shap_feature_importance.png")

class ModelExplainer:
    def __init__(self):
        self.explainer_config = ModelExplainerConfig()

    def initiate_model_explainer(self, test_array):
        try:
            logging.info("SHAP Evaluation shuru ho rahi hai")
            
            X_test = test_array[:, :-1]
            
            model_path = os.path.join("artifacts", "model.pkl")
            
            with open(model_path, "rb") as file_obj:
                model = pickle.load(file_obj)
                
            explainer = shap.Explainer(model.predict, X_test)
            
            shap_values = explainer(X_test)
            
            import matplotlib.pyplot as plt
            
            plt.figure()
            
            shap.summary_plot(shap_values, X_test, show=False)
            
            plt.savefig(self.explainer_config.explainer_plot_path, bbox_inches='tight')
            
            plt.close()
            
        except Exception as e:
            raise CustomException(e, sys)
import os
import sys
from src.components.data_transformation import DataTransformation
from src.exception import  CustomException
from src.logger import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

@dataclass
class DataIngestionConfig:
    train_data_path:str=os.path.join('artifacts', 'train.csv')
    test_data_path:str= os.path.join('artifacts', 'test.csv')
    raw_data_path:str = os.path.join('artifacts','data.csv')

class DataIngestion:
    def __init__(self):
        self.ingestion_config=DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Starting data ingestion method")

        try:
            df=pd.read_csv("src/components/osteoporosis.csv")
            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            df.to_csv(self.ingestion_config.raw_data_path,index=False,header=True)
            logging.info("Train test split initiated")

            train_set,test_set=train_test_split(df,test_size=0.2,random_state=42)
            train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
            test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)

            logging.info("Data ingestion successfully")

            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )
        except Exception as e:
            raise CustomException(e,sys)
        

if __name__ == "__main__":
    print("🚀 Project Testing Start Ho Rahi Hai...\n")

    # STEP 1: INGESTION
    obj = DataIngestion()
    train_data_path, test_data_path = obj.initiate_data_ingestion()

    # STEP 2: TRANSFORMATION
    from src.components.data_transformation import DataTransformation
    data_transformation = DataTransformation()
    train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation(train_data_path, test_data_path)

    # STEP 3: TRAINING
    from src.components.model_trainer import ModelTrainer
    model_trainer = ModelTrainer()
    best_score = model_trainer.initiate_model_trainer(train_arr, test_arr)
    
    # STEP 4: EVALUATION (Yeh naya part humne joda hai)
    print("⏳ Step 4: Model Evaluation chal raha hai...")
    from src.components.model_evaluation import ModelEvaluation
    model_eval = ModelEvaluation()
    model_eval.initiate_model_evaluate(test_arr) 

    # --- STEP 5: MODEL EXPLANATION (SHAP) ---
    print("⏳ Step 5: Model Explanation (SHAP) chal raha hai...")
    
    from src.components.model_explainer import ModelExplainer
    
    model_explainer = ModelExplainer()
    
    model_explainer.initiate_model_explainer(test_arr)
    
    print("✅ Model Explanation Done! SHAP plot saved in artifacts folder.\n")
    
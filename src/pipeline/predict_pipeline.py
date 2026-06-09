import sys
import os
import pandas as pd
from src.exception import CustomException
from src.utils import load_object

class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")
            preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")
            
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)
            
            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            return preds
            
        except Exception as e:
            raise CustomException(e, sys)
        
class CustomData:
    def __init__(self, age: int, gender: str, hormonal_changes: str, family_history: str, 
                 race_ethnicity: str, body_weight: str, calcium_intake: str, vitamin_d_intake: str, 
                 physical_activity: str, smoking: str, alcohol_consumption: str, 
                 medical_conditions: str, medications: str, prior_fractures: str):
                 
        self.age = age
        self.gender = gender
        self.hormonal_changes = hormonal_changes
        self.family_history = family_history
        self.race_ethnicity = race_ethnicity
        self.body_weight = body_weight
        self.calcium_intake = calcium_intake
        self.vitamin_d_intake = vitamin_d_intake
        self.physical_activity = physical_activity
        self.smoking = smoking
        self.alcohol_consumption = alcohol_consumption
        self.medical_conditions = medical_conditions
        self.medications = medications
        self.prior_fractures = prior_fractures

    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "Age": [self.age],
                "Gender": [self.gender],
                "Hormonal Changes": [self.hormonal_changes],
                "Family History": [self.family_history],
                "Race/Ethnicity": [self.race_ethnicity],
                "Body Weight": [self.body_weight],
                "Calcium Intake": [self.calcium_intake],
                "Vitamin D Intake": [self.vitamin_d_intake],
                "Physical Activity": [self.physical_activity],
                "Smoking": [self.smoking],
                "Alcohol Consumption": [self.alcohol_consumption],
                "Medical Conditions": [self.medical_conditions],
                "Medications": [self.medications],
                "Prior Fractures": [self.prior_fractures]
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)
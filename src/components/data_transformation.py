import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


class OsteoporosisFeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        try:
            X_enhanced = X.copy()
            
            
            if 'Hormonal Changes' in X_enhanced.columns and 'Age' in X_enhanced.columns:
                X_enhanced['Age_Hormonal_Risk'] = X_enhanced['Age'] * (X_enhanced['Hormonal Changes'] == 'Postmenopausal').astype(int)
                
            
            if 'Body Weight' in X_enhanced.columns and 'Age' in X_enhanced.columns:
                X_enhanced['Age_Underweight_Risk'] = X_enhanced['Age'] * (X_enhanced['Body Weight'] == 'Underweight').astype(int)
                
            
            if 'Physical Activity' in X_enhanced.columns and 'Calcium Intake' in X_enhanced.columns:
                X_enhanced['Sedentary_LowCalcium'] = (X_enhanced['Physical Activity'] == 'Sedentary').astype(int) * (X_enhanced['Calcium Intake'] == 'Low').astype(int)
                
            
            if 'Family History' in X_enhanced.columns and 'Age' in X_enhanced.columns:
                X_enhanced['FamilyHistory_Age_Risk'] = (X_enhanced['Family History'] == 'Yes').astype(int) * X_enhanced['Age']
                
            
            risk_factors = []
            if 'Prior Fractures' in X_enhanced.columns:
                risk_factors.append((X_enhanced['Prior Fractures'] == 'Yes').astype(int))
            if 'Family History' in X_enhanced.columns:
                risk_factors.append((X_enhanced['Family History'] == 'Yes').astype(int))
            if 'Smoking' in X_enhanced.columns:
                risk_factors.append((X_enhanced['Smoking'] == 'Yes').astype(int))
                
            if risk_factors:
                X_enhanced['Combined_Risk_Score'] = sum(risk_factors)
            else:
                X_enhanced['Combined_Risk_Score'] = 0
                
            return X_enhanced
            
        except Exception as e:
            raise CustomException(e, sys)

@dataclass
class DataTranformConfig:
    preprocessor_obj_file_path = os.path.join('artifacts', 'preprocessor.pkl')

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTranformConfig()
        
    def get_data_transformer_object(self):
        try:
            
            numerical_columns = ["Age", "Age_Hormonal_Risk", "Age_Underweight_Risk", "Sedentary_LowCalcium", "FamilyHistory_Age_Risk", "Combined_Risk_Score"] 
            categorical_columns = [
                "Gender", "Hormonal Changes", "Family History", "Race/Ethnicity",
                "Body Weight", "Calcium Intake", "Vitamin D Intake", "Physical Activity",
                "Smoking", "Alcohol Consumption", "Medical Conditions", "Medications",
                "Prior Fractures"
            ]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
                    ("scaler", StandardScaler(with_mean=False))
                ]
            )

            logging.info(f"Categorical columns: {categorical_columns}")
            logging.info(f"Numerical columns: {numerical_columns}")

            preprocessor = ColumnTransformer(
                [
                    ("num_pipeline", num_pipeline, numerical_columns),
                    ("cat_pipeline", cat_pipeline, categorical_columns)
                ]
            )

            
            final_pipeline = Pipeline(
                steps=[
                    ("feature_engineering", OsteoporosisFeatureEngineering()),
                    ("preprocessing", preprocessor)
                ]
            )

            return final_pipeline
            
        except Exception as e:
            raise CustomException(e, sys)
        
    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Train aur Test data read ho gaya hai")

            preprocessing_obj = self.get_data_transformer_object()

            target_column_name = "Osteoporosis"

            input_feature_train_df = train_df.drop(columns=[target_column_name], axis=1)
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=[target_column_name], axis=1)
            target_feature_test_df = test_df[target_column_name]

            logging.info("Preprocessor ko Train aur Test data par apply kar rahe hain...")

            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            train_arr = np.c_[input_feature_train_arr, np.array(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logging.info("Processed object ko save kar rahe hain...")

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
            
        except Exception as e:
            raise CustomException(e, sys)
import streamlit as st
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

def main():
    st.set_page_config(page_title="Osteoporosis Predictor", page_icon="🦴")
    
    st.title("Osteoporosis Risk Prediction System")
    
    st.write("Please fill up patient details below.")

    with st.form("osteoporosis_form"):
            st.subheader("Patient Medical History")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age = st.number_input("Age (Umar)", min_value=10, max_value=120, value=50)
                gender = st.selectbox("Gender", ["Male", "Female"])
                race_ethnicity = st.selectbox("Race/Ethnicity", ["Caucasian", "African American", "Asian", "Hispanic", "Other"])
                body_weight = st.selectbox("Body Weight", ["Underweight", "Normal", "Overweight"])
                
            with col2:
                family_history = st.selectbox("Family History", ["Yes", "No"])
                hormonal_changes = st.selectbox("Hormonal Changes", ["Normal", "Postmenopausal"])
                calcium_intake = st.selectbox("Calcium Intake", ["Low", "Sufficient"])
                vitamin_d_intake = st.selectbox("Vitamin D Intake", ["Low", "Sufficient"])
                physical_activity = st.selectbox("Physical Activity", ["Sedentary", "Active"])
                
            with col3:
                smoking = st.selectbox("Smoking", ["Yes", "No"])
                alcohol_consumption = st.selectbox("Alcohol Consumption", ["None", "Moderate"])
                medical_conditions = st.selectbox("Medical Conditions", ["None", "Rheumatoid Arthritis", "Hyperthyroidism"])
                medications = st.selectbox("Medications", ["None", "Corticosteroids"])
                prior_fractures = st.selectbox("Prior Fractures", ["Yes", "No"])

            submit_button = st.form_submit_button(label="Predict Osteoporosis Risk")

            if submit_button:
                # Initialize CustomData with form inputs
                data = CustomData(
                    age=age,
                    gender=gender,
                    hormonal_changes=hormonal_changes,
                    family_history=family_history,
                    race_ethnicity=race_ethnicity,
                    body_weight=body_weight,
                    calcium_intake=calcium_intake,
                    vitamin_d_intake=vitamin_d_intake,
                    physical_activity=physical_activity,
                    smoking=smoking,
                    alcohol_consumption=alcohol_consumption,
                    medical_conditions=medical_conditions,
                    medications=medications,
                    prior_fractures=prior_fractures
                )
            
                # Convert object to Pandas DataFrame
                pred_df = data.get_data_as_data_frame()
                
                # Initialize prediction pipeline
                predict_pipeline = PredictPipeline()
                
                # Get the prediction array
                results = predict_pipeline.predict(pred_df)
                
                # Display the output on the web page
                st.subheader("Prediction Result")
            
                if results[0] == 1:
                    st.error("High Risk of Osteoporosis Detected. Please consult a doctor.")
                else:
                    st.success("Low Risk of Osteoporosis. Maintain a healthy lifestyle.")

if __name__ == "__main__":
    main()
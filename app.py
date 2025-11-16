import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

st.set_page_config(layout="wide", page_title="Breast Cancer Predictor")

@st.cache_resource
def load_models():
    try:
        model = joblib.load('model.pkl')
        scaler = joblib.load('scaler.pkl')
        selector = joblib.load('selector.pkl')
        return model, scaler, selector
    except FileNotFoundError:
        return None, None, None

@st.cache_data
def get_feature_info():
    cancer = load_breast_cancer()
    feature_names = cancer.feature_names
    df = pd.DataFrame(cancer.data, columns=feature_names)
    feature_means = df.mean().to_dict()
    return feature_names, feature_means

model, scaler, selector = load_models()
feature_names, feature_means = get_feature_info()

if model is None or scaler is None or selector is None:
    st.error("Error: Model files not found. Please make sure 'logistic_model.pkl', 'scaler.pkl', and 'selector.pkl' are in the same directory.")
else:
    st.title('Breast Cancer Predictor (Logistic Regression)')
    st.write('Enter the tumor features in the sidebar to predict if it is benign or malignant.')

    st.sidebar.header('Input Tumor Features')
    
    inputs = {}
    for feature in feature_names:
        inputs[feature] = st.sidebar.number_input(
            label=feature.replace('_', ' ').title(),
            value=feature_means[feature],
            format="%.4f"
        )

    if st.sidebar.button('Predict'):
        input_df = pd.DataFrame([inputs])
        
        try:
            input_selected = selector.transform(input_df)
            input_scaled = scaler.transform(input_selected)
            
            prediction = model.predict(input_scaled)
            prediction_proba = model.predict_proba(input_scaled)
            
            st.subheader('Prediction Result')
            
            if prediction[0] == 1:
                st.error('Prediction: Malignant')
            else:
                st.success('Prediction: Benign')
            
            st.subheader('Prediction Confidence')
            
            proba_df = pd.DataFrame({
                'Class': ['Benign (0)', 'Malignant (1)'],
                'Probability': [f"{prediction_proba[0][0]*100:.2f}%", f"{prediction_proba[0][1]*100:.2f}%"]
            })
            st.table(proba_df)

            with st.expander("Show Model and Feature Details"):
                st.write("The logistic regression model made this prediction using the following 15 (out of 30) selected features after scaling:")
                
                try:
                    kept_features = selector.get_feature_names_out(feature_names)
                    st.write(list(kept_features))
                except Exception as e:
                    st.write("Could not retrieve feature names from selector.")

                st.write("The raw input values provided were:")
                st.dataframe(input_df)

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
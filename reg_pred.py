import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

# Load the trained model
model = tf.keras.models.load_model('reg_model.h5')

# Load the scaler and encoders
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

with open('onehot_encoder_geo.pkl', 'rb') as f:
    onehot_encoder = pickle.load(f)

# Define the Streamlit app
st.title("Estimate your salary")

# Input fields  
geography = st.selectbox('Geography', onehot_encoder.categories_[0])
gender = st.selectbox('Gender', label_encoder.classes_)
age = st.slider ('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
exited = st.selectbox('Exited', [0, 1])
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

# Prepare the input data    
input_data=pd.DataFrame({
    'Gender': [label_encoder.transform([gender])[0]],
    'Age': [age],
    'Balance': [balance],
    'CreditScore': [credit_score],
    'Exited': [exited],
    'Tenure': [tenure],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member]
})

# One-hot encode the geography  

geo_encoded = onehot_encoder.transform([[geography]]).toarray()
geo_df = pd.DataFrame(geo_encoded, columns=onehot_encoder.get_feature_names_out(['Geography']))

# Combine all features
input_data = pd.concat([input_data.reset_index(drop=True), geo_df], axis=1)

# Align columns to scaler's expected feature names
if hasattr(scaler, 'feature_names_in_'):
    input_data = input_data.reindex(columns=scaler.feature_names_in_, fill_value=0)

# Scale the input data
input_data_scaled = scaler.transform(input_data)    

# Predict the salary
prediction = model.predict(input_data_scaled)
predicted_salary = prediction[0][0]

# Display the predicted salary
st.subheader(f"Estimated Salary: ${predicted_salary:.2f}")

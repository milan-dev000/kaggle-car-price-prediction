import pandas as pd
import numpy as np
import pickle as pk
import streamlit as st

# Load trained model
loaded_model = pk.load(open('model.pkl', 'rb'))

st.header('Car Price Prediction ML Model')

# Load datasets
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Drop unnecessary columns that may cause mismatch
if 'IsTrain' in train.columns:
    train.drop(columns=['IsTrain'], inplace=True)
if 'price' in train.columns:  # Target variable should be removed
    train.drop(columns=['price'], inplace=True)

# Merge train and test for consistent encoding
all_data = pd.concat([train, test.drop('Id', axis=1)], axis=0)

# Function to extract brand name
def get_brand_name(model_name):
    return model_name.split(' ')[0].strip()

all_data['model'] = all_data['model'].apply(get_brand_name)

# User Inputs
selected_model = st.selectbox('Select Car Brand', all_data['model'].unique())
year = st.slider('Car Manufactured Year', 1994, 2025)
running = st.slider('No of kms Driven', 11, 200000)
motor_type = st.selectbox('Motor type', all_data['motor_type'].unique())
wheel = st.selectbox('Wheel type', all_data['wheel'].unique())
color = st.selectbox('Select color', all_data['color'].unique())
car_type = st.selectbox('Car Type', all_data['type'].unique())
status = st.selectbox('Status of car', all_data['status'].unique())
motor_volume = st.slider('Motor Volume', 0.1, 99.0)

if st.button("Predict"):
    # Create DataFrame
    input_data_model = pd.DataFrame(
        [[selected_model, year, motor_type, running, wheel, color, car_type, status, motor_volume]],
        columns=['model', 'year', 'motor_type', 'running', 'wheel', 'color', 'type', 'status', 'motor_volume']
    )

    # Encoding categorical values
    encoding_mappings = {
        'status': ['excellent', 'good', 'crashed', 'normal', 'new'],
        'type': ['sedan', 'suv', 'Universal', 'Coupe', 'pickup', 'hatchback', 'minivan / minibus'],
        'color': ['skyblue', 'black', 'other', 'golden', 'blue', 'gray', 'silver', 'white', 'clove',
                  'orange', 'red', 'green', 'cherry', 'brown', 'beige', 'purple', 'pink'],
        'wheel': ['left'],
        'motor_type': ['petrol', 'gas', 'petrol and gas', 'diesel', 'hybrid'],
        'model': ['toyota', 'mercedes-benz', 'kia', 'nissan', 'hyundai']
    }

    for col, values in encoding_mappings.items():
        input_data_model[col].replace(values, list(range(1, len(values) + 1)), inplace=True)

    # Ensure correct column order
    missing_cols = set(train.columns) - set(input_data_model.columns)
    for col in missing_cols:
        input_data_model[col] = 0  # Add missing columns with default values

    input_data_model = input_data_model[train.columns]  # Ensure order matches training data

    # Display Input Data
    st.write(input_data_model)

    # Predict using trained model
    try:
        car_price_prediction = loaded_model.predict(input_data_model)
        st.markdown(f'Car Price is predicted to be **{car_price_prediction[0]}**')
    except ValueError as e:
        st.error(f"Prediction Error: {e}")


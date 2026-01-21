import streamlit as st
import pandas as pd 
import requests

st.set_page_config(page_title='Iris Flowers Predictor',layout='centered')

st.title("🌸 Iris Flower Prediction App")
st.write("Enter flower measurements to predict species")

sepal_length = st.number_input('Sepal_length',min_value=0.0,step=0.1)
sepal_width = st.number_input('sepal_width',min_value=0.0,step=0.1)
petal_length = st.number_input('petal_length ',min_value=0.0,step=0.1)
petal_width = st.number_input('petal_width',min_value=0.0,step=0.1)

if st.button("Predict"):
    input_data = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }

    response = requests.post(
        "http://localhost:8000/predict",
        json=input_data
    )

    result = response.json()
    st.success(f"🌼 Flower is: {result}")

import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("model.pkl", "rb"))

st.title("AI Disease Prediction System")

st.write("Select your symptoms:")

fever = st.checkbox("Fever")
cough = st.checkbox("Cough")
headache = st.checkbox("Headache")
fatigue = st.checkbox("Fatigue")
chest_pain = st.checkbox("Chest Pain")
breath_short = st.checkbox("Shortness of Breath")

if st.button("Predict Disease"):
    input_data = np.array([
        int(fever),
        int(cough),
        int(headache),
        int(fatigue),
        int(chest_pain),
        int(breath_short)
    ]).reshape(1, -1)

    prediction = model.predict(input_data)

    st.success("Predicted Disease: " + prediction[0])
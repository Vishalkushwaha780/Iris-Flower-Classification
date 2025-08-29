import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('iris_classifier.pkl')

# Mapping of numeric prediction to species name and image URL
species_dict = {
    0: {
        'name': 'Iris-setosa',
        'image': 'C:/Users/ASUS/Desktop/Iris_model/download.jpeg'
    },
    1: {
        'name': 'Iris-versicolor',
        'image': 'C:/Users/ASUS/Desktop/Iris_model/Iris_vericolor.jpeg'
    },
    2: {
        'name': 'Iris-virginica',
        'image': 'C:/Users/ASUS/Desktop/Iris_model/iris virginica.jpeg'
    }
}

st.title("🌸 FloraSense: Iris Species Classification")
st.write("""
Enter the measurements of the iris flower below, and the model will predict its species.
""")

# Input sliders for flower features
sepal_length = st.slider('Sepal Length (cm)', 4.0, 8.0, 5.8)
sepal_width = st.slider('Sepal Width (cm)', 2.0, 4.5, 3.0)
petal_length = st.slider('Petal Length (cm)', 1.0, 7.0, 4.35)
petal_width = st.slider('Petal Width (cm)', 0.1, 2.5, 1.3)

# Prepare the feature input for prediction
input_data = pd.DataFrame({
    'SepalLengthCm': [sepal_length],
    'SepalWidthCm': [sepal_width],
    'PetalLengthCm': [petal_length],
    'PetalWidthCm': [petal_width]
})

# Predict and display results
if st.button('Predict Species'):
    pred_label = model.predict(input_data)[0]
    species = species_dict[pred_label]['name']
    image_url = species_dict[pred_label]['image']
    st.success(f"The predicted Iris species is: **{species}**")
    st.image(image_url, caption=species, use_container_width=True)

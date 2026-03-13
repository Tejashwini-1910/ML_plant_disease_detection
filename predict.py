import tensorflow as tf
import numpy as np
import cv2

# Load model
model = tf.keras.models.load_model("model/plant_disease_model.keras")

# Class names from your dataset
class_names = [
'Pepper__bell___Bacterial_spot', 
'Pepper__bell___healthy', 
'Potato___Early_blight', 
'Potato___Late_blight', 
'Potato___healthy', 
'Tomato_Bacterial_spot', 
'Tomato_Early_blight', 
'Tomato_Late_blight', 
'Tomato_Leaf_Mold', 
'Tomato_Septoria_leaf_spot', 
'Tomato_Spider_mites_Two_spotted_spider_mite', 
'Tomato__Target_Spot',
'Tomato__Tomato_YellowLeaf__Curl_Virus', 
'Tomato__Tomato_mosaic_virus', 
'Tomato_healthy'
]


def predict_disease(image_path):

    img = cv2.imread(image_path)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0]

    print("\n===== MODEL PREDICTIONS =====")

    for i, prob in enumerate(prediction):
        print(f"Class {i} : {class_names[i]} → {prob:.4f}")

    best_index = np.argmax(prediction)
    best_disease = class_names[best_index]
    confidence = prediction[best_index] * 100

    print("\nBEST PREDICTION:")
    print(best_disease, confidence)

    return f"{best_disease} ({confidence:.2f}% confidence)"
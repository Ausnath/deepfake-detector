from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import tensorflow as tf
import numpy as np
from PIL import Image
import os

MODEL_PATH = r"D:\Projects\deepfake_detector\deepfake_model.h5"
model = None

def load_model():
    global model
    if model is None:
        model = tf.keras.models.load_model(MODEL_PATH)
    return model

def index(request):
    context = {}
    
    if request.method == 'POST' and request.FILES.get('image'):
        uploaded_file = request.FILES['image']
        fs = FileSystemStorage()
        filename = fs.save(uploaded_file.name, uploaded_file)
        file_url = fs.url(filename)
        file_path = fs.path(filename)
        
        img = Image.open(file_path).resize((64, 64))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        m = load_model()
        prediction = m.predict(img_array)[0][0]
        
        if prediction > 0.5:
            result = "REAL"
            confidence = round(prediction * 100, 2)
            color = "green"
        else:
            result = "FAKE"
            confidence = round((1 - prediction) * 100, 2)
            color = "red"
        
        context = {
            'result': result,
            'confidence': confidence,
            'color': color,
            'image_url': file_url
        }
    
    return render(request, 'index.html', context)
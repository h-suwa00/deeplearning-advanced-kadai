from django.shortcuts import render
from .forms import ImageUploadForm
from django.conf import settings
from io import BytesIO
import os
from tensorflow.keras.applications.vgg16 import decode_predictions, preprocess_input
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

def predict(request):
    if request.method == 'GET':
        form = ImageUploadForm()
        return render(request, 'home.html', {'form': form})
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            img_file = form.cleaned_data['image']
            img_file = BytesIO(img_file.read())
            unknown_img = load_img(img_file, target_size=(224, 224))
            unknown_array = img_to_array(unknown_img)
            unknown_array = unknown_array.reshape((1, 224, 224, 3))
            unknown_array = preprocess_input(unknown_array)

            model = VGG16(weights='imagenet')
            result = model.predict(unknown_array)
            prediction = decode_predictions(result)[0]

            img_data = request.POST.get('img_data')

            return render(request, 'home.html', {'form': form, 'prediction': prediction, 'img_data': img_data})
        else:
            form = ImageUploadForm()
            return render(request, 'home.html', {'form': form})
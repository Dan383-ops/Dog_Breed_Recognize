from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import json

app = Flask(__name__)
CORS(app)

model = keras.models.load_model('dog_breed_model_final.keras')

with open('class_indices.json', 'r', encoding='utf-8') as f:
    class_indices = json.load(f)

idx_to_class = {int(v): k for k, v in class_indices.items()}

print(f"Модель загружена! Классов: {len(class_indices)}")

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    image_bytes = file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array, verbose=0)
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    top_3_probabilities = predictions[0][top_3_indices]
    
    results = []
    for i, (idx, prob) in enumerate(zip(top_3_indices, top_3_probabilities)):
        breed_name = idx_to_class[idx]
        results.append({
            'rank': i + 1,
            'breed': breed_name,
            'probability': float(prob) * 100
        })
    
    return jsonify({
        'predictions': results,
        'status': 'success',
        'total_breeds': len(class_indices)
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'total_classes': len(class_indices)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
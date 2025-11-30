import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json

data_dir = 'dogs_class/'
image_size = (224, 224)
batch_size = 32

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=False
)

class_indices = train_generator.class_indices
print("Правильный порядок классов:")
for class_name, index in class_indices.items():
    print(f"{index}: {class_name}")

with open('class_indices.json', 'w', encoding='utf-8') as f:
    json.dump(class_indices, f, indent=4, ensure_ascii=False)

print(f"\nВсего классов: {len(class_indices)}")
print("Сохранено в class_indices.json")
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt

# Paths
TRAIN_PATH = r"D:\Projects\deepfake_detector\Datasets\real_vs_fake\real-vs-fake\train"
VALID_PATH = r"D:\Projects\deepfake_detector\Datasets\real_vs_fake\real-vs-fake\valid"
MODEL_PATH = r"D:\Projects\deepfake_detector\deepfake_model.h5"

print("Loading dataset...")
train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    zoom_range=0.2,
    rotation_range=10
)
valid_datagen = ImageDataGenerator(rescale=1./255)

training_set = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=(64, 64),
    batch_size=64,
    class_mode='binary'
)

valid_set = valid_datagen.flow_from_directory(
    VALID_PATH,
    target_size=(64, 64),
    batch_size=64,
    class_mode='binary'
)

print(f"Classes: {training_set.class_indices}")

# Simple CNN — trains faster, works better on CPU
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

callbacks = [
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=3, verbose=1, restore_best_weights=True)
]

print("\nTraining started...")
history = model.fit(
    training_set,
    epochs=10,
    validation_data=valid_set,
    callbacks=callbacks
)

# Plot
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.title('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss')
plt.legend()

plt.tight_layout()
plt.savefig(r'D:\Projects\deepfake_detector\training_results.png')
plt.show()
print(f"\nDone! Model saved to {MODEL_PATH}")
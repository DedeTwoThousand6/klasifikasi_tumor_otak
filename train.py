import os
import shutil
import pathlib
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import json

# Konfigurasi
DATA_DIR = "data"
COMBINED_DIR = "data_combined"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "brain_tumor_cnn.h5")
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 20

def combine_datasets():
    """Menggabungkan data dari folder Training dan Testing ke satu folder data_combined"""
    print("Menggabungkan dataset untuk split 80/20...")
    if os.path.exists(COMBINED_DIR):
        shutil.rmtree(COMBINED_DIR)
    
    os.makedirs(COMBINED_DIR, exist_ok=True)
    
    classes = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
    for cls in classes:
        os.makedirs(os.path.join(COMBINED_DIR, cls), exist_ok=True)
        
        # Copy from Training
        train_path = os.path.join(DATA_DIR, "Training", cls)
        if os.path.exists(train_path):
            for file in os.listdir(train_path):
                src = os.path.join(train_path, file)
                dst = os.path.join(COMBINED_DIR, cls, f"train_{file}")
                shutil.copy2(src, dst)
                
        # Copy from Testing
        test_path = os.path.join(DATA_DIR, "Testing", cls)
        if os.path.exists(test_path):
            for file in os.listdir(test_path):
                src = os.path.join(test_path, file)
                dst = os.path.join(COMBINED_DIR, cls, f"test_{file}")
                shutil.copy2(src, dst)
    print("Dataset berhasil digabungkan.")

def build_model(num_classes):
    model = models.Sequential([
        layers.InputLayer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        layers.Rescaling(1./255),
        
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    # 1. Siapkan data gabungan
    combine_datasets()
    
    # 2. Buat generator data (80% Train, 20% Val)
    print("\nMemuat dataset...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        COMBINED_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        COMBINED_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )
    
    class_names = train_ds.class_names
    print(f"Kelas terdeteksi: {class_names}")
    
    # Simpan nama kelas
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "classes.json"), "w") as f:
        json.dump(class_names, f)
        
    # Optimasi performa loading data
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    # 3. Build & Train Model
    print("\nMembangun model CNN...")
    model = build_model(len(class_names))
    model.summary()
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ModelCheckpoint(filepath=MODEL_PATH, save_best_only=True, monitor='val_accuracy')
    ]
    
    print("\nMemulai proses training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    
    print(f"\nProses training selesai! Model disimpan di: {MODEL_PATH}")

if __name__ == '__main__':
    main()

"""
Training script for Terrain Classification using EuroSAT dataset.
This is a demonstration script for the BEL internship project.
"""
import tensorflow as tf
from tensorflow.keras import layers, models
import os

# Hyperparameters
IMG_HEIGHT = 64
IMG_WIDTH = 64
BATCH_SIZE = 32
EPOCHS = 10
DATASET_PATH = '../dataset/EuroSAT'

def build_cnn_model(num_classes):
    """Builds a basic CNN architecture for terrain classification."""
    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    print("Initializing Terrain Classification Training Pipeline...")
    
    # Note: For actual execution, ensure EuroSAT dataset is downloaded to dataset/EuroSAT
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset path {DATASET_PATH} not found. Please download EuroSAT dataset.")
        print("Creating mock directory structure for demonstration.")
        os.makedirs(DATASET_PATH, exist_ok=True)
        return
        
    # Example dataset loading (Requires actual dataset to run)
    # train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    #     DATASET_PATH,
    #     validation_split=0.2,
    #     subset="training",
    #     seed=123,
    #     image_size=(IMG_HEIGHT, IMG_WIDTH),
    #     batch_size=BATCH_SIZE)
        
    # val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    #     DATASET_PATH,
    #     validation_split=0.2,
    #     subset="validation",
    #     seed=123,
    #     image_size=(IMG_HEIGHT, IMG_WIDTH),
    #     batch_size=BATCH_SIZE)

    # model = build_cnn_model(num_classes=6)
    # model.summary()
    
    # print("Starting training...")
    # history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
    
    # os.makedirs('saved_models', exist_ok=True)
    # model.save('saved_models/terrain_classifier.h5')
    # print("Model saved successfully.")

if __name__ == '__main__':
    main()

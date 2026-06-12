# model_training.py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def generate_synthetic_sequences(samples_per_class=600, length=50):
    """Generates synthetic ECG-like waveforms with frequency differences."""
    X = []
    y = []
    
    t = np.linspace(0, 10, length)
    
    for i in range(samples_per_class):
        # Class 0: Normal Rhythm
        noise = np.random.normal(0, 0.15, length)
        normal_wave = np.sin(1.5 * t) + noise
        X.append(normal_wave)
        y.append(0)
        
        # Class 1: Tachycardia (Fast Rhythm)
        noise = np.random.normal(0, 0.15, length)
        fast_wave = np.sin(3.5 * t) + noise
        X.append(fast_wave)
        y.append(1)
        
        # Class 2: Bradycardia (Slow Rhythm)
        noise = np.random.normal(0, 0.15, length)
        slow_wave = np.sin(0.6 * t) + noise
        X.append(slow_wave)
        y.append(2)
        
    X = np.array(X)
    y = np.array(y)
    X = np.expand_dims(X, axis=-1)
    
    return X, y

def compile_lstm(length=50):
    """Compiles a sequential LSTM model for raw numerical arrays."""
    model = models.Sequential([
        layers.Input(shape=(length, 1)),
        layers.LSTM(32, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(3, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    length = 50
    X, y = generate_synthetic_sequences(samples_per_class=800, length=length)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    y_train_cat = to_categorical(y_train, 3)
    y_val_cat = to_categorical(y_val, 3)
    
    model = compile_lstm(length)
    model.summary()
    
    print("\nTraining Time-Series LSTM model...")
    model.fit(
        X_train, y_train_cat,
        epochs=15,
        batch_size=32,
        validation_data=(X_val, y_val_cat),
        verbose=1
    )
    
    model_name = "sequence_lstm_model.h5"
    model.save(model_name)
    print(f"\nModel training finished. Saved model artifact as '{model_name}'.")

if __name__ == '__main__':
    main()
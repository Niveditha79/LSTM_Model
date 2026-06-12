# evaluation.py
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from model_training import generate_synthetic_sequences

def main():
    model_path = 'sequence_lstm_model.h5'
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found. Run model_training.py first.")
        return

    print("Generating validation test sequences...")
    length = 50
    X_test, y_test = generate_synthetic_sequences(samples_per_class=200, length=length)
    y_test_categorical = to_categorical(y_test, 3)
    
    model = tf.keras.models.load_model(model_path)
    
    print("\nEvaluating model on the test sequence dataset...")
    test_loss, test_acc = model.evaluate(X_test, y_test_categorical, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    predictions = model.predict(X_test)
    predicted_classes = np.argmax(predictions, axis=1)
    
    target_names = ['Normal', 'Tachycardia', 'Bradycardia']
    print("\nDetailed Sequence Classification Metrics:")
    print(classification_report(y_test, predicted_classes, target_names=target_names))
    
    print("Generating confusion matrix plot...")
    cm = confusion_matrix(y_test, predicted_classes)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    
    plot_filename = "confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(plot_filename)
    print(f"Confusion matrix image saved as '{plot_filename}'.")

if __name__ == '__main__':
    main()
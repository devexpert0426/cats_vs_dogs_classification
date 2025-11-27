"""
Evaluation script for Cat/Dog classification model
"""
import os
import argparse
import numpy as np
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import create_test_generator


def evaluate_model(model_path, test_dir, img_size=(150, 150), batch_size=32):
    """
    Evaluate the trained model on test data.
    
    Args:
        model_path: Path to the saved model file
        test_dir: Path to the test data directory
        img_size: Tuple of (height, width) for image resizing
        batch_size: Batch size for evaluation
    """
    print("="*60)
    print("Cat/Dog Classification - Evaluation")
    print("="*60)
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    model = keras.models.load_model(model_path)
    
    # Create test generator
    print("\nLoading test data...")
    test_generator = create_test_generator(
        test_dir, img_size=img_size, batch_size=batch_size
    )
    
    print(f"Test samples: {test_generator.samples}")
    print(f"Classes: {list(test_generator.class_indices.keys())}")
    
    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_accuracy = model.evaluate(
        test_generator,
        steps=test_generator.samples // batch_size,
        verbose=1
    )
    
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Get predictions for detailed metrics
    print("\nGenerating predictions for detailed metrics...")
    predictions = model.predict(test_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_generator.classes
    
    # Classification report
    class_names = list(test_generator.class_indices.keys())
    print("\n" + "="*60)
    print("Classification Report")
    print("="*60)
    print(classification_report(
        true_classes,
        predicted_classes,
        target_names=class_names
    ))
    
    # Confusion matrix
    print("\n" + "="*60)
    print("Confusion Matrix")
    print("="*60)
    cm = confusion_matrix(true_classes, predicted_classes)
    print(f"\n{'':<10} {'Predicted':<20}")
    print(f"{'':<10} {class_names[0]:<10} {class_names[1]:<10}")
    print(f"Actual {class_names[0]:<6} {cm[0][0]:<10} {cm[0][1]:<10}")
    print(f"      {class_names[1]:<6} {cm[1][0]:<10} {cm[1][1]:<10}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate Cat/Dog Classification Model')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the saved model file')
    parser.add_argument('--test_dir', type=str, default='data/test',
                        help='Path to test data directory')
    parser.add_argument('--img_size', type=int, nargs=2, default=[150, 150],
                        help='Image size (height width)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    
    args = parser.parse_args()
    
    evaluate_model(
        model_path=args.model_path,
        test_dir=args.test_dir,
        img_size=tuple(args.img_size),
        batch_size=args.batch_size
    )


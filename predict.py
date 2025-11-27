"""
Prediction script for single image classification
"""
import os
import argparse
import numpy as np
from tensorflow import keras
from data_loader import load_single_image, get_class_names
import matplotlib.pyplot as plt


def predict_image(model_path, image_path, img_size=(150, 150), show_image=True):
    """
    Predict the class of a single image.
    
    Args:
        model_path: Path to the saved model file
        image_path: Path to the image file to predict
        img_size: Tuple of (height, width) for image resizing
        show_image: Whether to display the image with prediction
    
    Returns:
        Predicted class name and confidence score
    """
    print("="*60)
    print("Cat/Dog Classification - Prediction")
    print("="*60)
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    model = keras.models.load_model(model_path)
    
    # Load and preprocess image
    print(f"\nLoading image: {image_path}")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    img_array = load_single_image(image_path, img_size=img_size)
    
    # Make prediction
    print("Making prediction...")
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    
    class_names = get_class_names()
    predicted_class = class_names[predicted_class_idx]
    
    # Print results
    print("\n" + "="*60)
    print("Prediction Results")
    print("="*60)
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
    print(f"\nAll probabilities:")
    for i, class_name in enumerate(class_names):
        print(f"  {class_name}: {predictions[0][i]:.4f} ({predictions[0][i]*100:.2f}%)")
    
    # Display image if requested
    if show_image:
        img = plt.imread(image_path)
        plt.figure(figsize=(8, 8))
        plt.imshow(img)
        plt.axis('off')
        plt.title(f'Prediction: {predicted_class}\nConfidence: {confidence*100:.2f}%',
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    return predicted_class, confidence


def predict_batch(model_path, image_dir, img_size=(150, 150)):
    """
    Predict classes for all images in a directory.
    
    Args:
        model_path: Path to the saved model file
        image_dir: Directory containing images to predict
        img_size: Tuple of (height, width) for image resizing
    
    Returns:
        List of predictions (image_path, predicted_class, confidence)
    """
    print("="*60)
    print("Cat/Dog Classification - Batch Prediction")
    print("="*60)
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    model = keras.models.load_model(model_path)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
    image_files = []
    for file in os.listdir(image_dir):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(image_dir, file))
    
    if not image_files:
        print(f"No image files found in {image_dir}")
        return []
    
    print(f"\nFound {len(image_files)} images")
    
    class_names = get_class_names()
    predictions = []
    
    # Predict each image
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {os.path.basename(image_path)}")
        try:
            img_array = load_single_image(image_path, img_size=img_size)
            pred = model.predict(img_array, verbose=0)
            predicted_class_idx = np.argmax(pred[0])
            confidence = pred[0][predicted_class_idx]
            predicted_class = class_names[predicted_class_idx]
            
            predictions.append({
                'image': os.path.basename(image_path),
                'class': predicted_class,
                'confidence': confidence
            })
            
            print(f"  -> {predicted_class} ({confidence*100:.2f}%)")
        except Exception as e:
            print(f"  -> Error: {str(e)}")
    
    # Summary
    print("\n" + "="*60)
    print("Batch Prediction Summary")
    print("="*60)
    for pred in predictions:
        print(f"{pred['image']:<30} {pred['class']:<10} {pred['confidence']*100:>6.2f}%")
    
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict Cat/Dog from Image')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the saved model file')
    parser.add_argument('--image_path', type=str, default=None,
                        help='Path to a single image file')
    parser.add_argument('--image_dir', type=str, default=None,
                        help='Path to directory containing images for batch prediction')
    parser.add_argument('--img_size', type=int, nargs=2, default=[150, 150],
                        help='Image size (height width)')
    parser.add_argument('--no_display', action='store_true',
                        help='Do not display the image')
    
    args = parser.parse_args()
    
    if args.image_path:
        predict_image(
            model_path=args.model_path,
            image_path=args.image_path,
            img_size=tuple(args.img_size),
            show_image=not args.no_display
        )
    elif args.image_dir:
        predict_batch(
            model_path=args.model_path,
            image_dir=args.image_dir,
            img_size=tuple(args.img_size)
        )
    else:
        parser.error("Either --image_path or --image_dir must be provided")


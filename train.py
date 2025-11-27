"""
Training script for Cat/Dog classification CNN model
"""
import os
import argparse
from tensorflow import keras
from model import create_cnn_model, create_improved_cnn_model
from data_loader import create_data_generators, create_huggingface_data_generators


def train_model(data_dir=None, model_type='basic', epochs=25, batch_size=32, 
                img_size=(150, 150), validation_split=0.2, save_dir='models',
                use_huggingface=False, hf_dataset_name="microsoft/cats_vs_dogs",
                hf_cache_dir=None, log_dir='logs'):
    """
    Train the CNN model for cat/dog classification.
    
    Args:
        data_dir: Path to the data directory containing 'train' folder (if not using Hugging Face)
        model_type: Type of model to use ('basic' or 'improved')
        epochs: Number of training epochs
        batch_size: Batch size for training
        img_size: Tuple of (height, width) for image resizing
        validation_split: Fraction of data to use for validation
        save_dir: Directory to save the trained model
        use_huggingface: Whether to use Hugging Face dataset
        hf_dataset_name: Name of the Hugging Face dataset
        hf_cache_dir: Directory to cache Hugging Face dataset
        log_dir: Directory to save TensorBoard logs
    """
    print("="*60)
    print("Cat/Dog Classification - Training")
    print("="*60)
    
    # Create data generators
    print("\nLoading and preprocessing data...")
    if use_huggingface:
        print(f"Using Hugging Face dataset: {hf_dataset_name}")
        train_generator, validation_generator = create_huggingface_data_generators(
            dataset_name=hf_dataset_name,
            img_size=img_size,
            batch_size=batch_size,
            validation_split=validation_split,
            cache_dir=hf_cache_dir
        )
    else:
        if data_dir is None:
            raise ValueError("data_dir must be provided when not using Hugging Face dataset")
        train_generator, validation_generator = create_data_generators(
            data_dir, img_size=img_size, batch_size=batch_size, 
            validation_split=validation_split
        )
    
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {validation_generator.samples}")
    if hasattr(train_generator, 'class_indices'):
        print(f"Classes: {list(train_generator.class_indices.keys())}")
    
    # Create model
    print(f"\nCreating {model_type} CNN model...")
    if model_type == 'improved':
        model = create_improved_cnn_model(input_shape=(*img_size, 3))
    else:
        model = create_cnn_model(input_shape=(*img_size, 3))
    
    model.summary()
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Create TensorBoard log directory with timestamp
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_log_dir = os.path.join(log_dir, f"{model_type}_{timestamp}")
    os.makedirs(tensorboard_log_dir, exist_ok=True)
    
    print(f"\nTensorBoard logs will be saved to: {tensorboard_log_dir}")
    print("To view TensorBoard, run: tensorboard --logdir", log_dir)
    
    # Callbacks
    callbacks = [
        keras.callbacks.TensorBoard(
            log_dir=tensorboard_log_dir,
            histogram_freq=1,  # Log weight histograms every epoch
            write_graph=True,  # Log the computation graph
            write_images=True,  # Log model weights as images
            update_freq='epoch',  # Log metrics every epoch
            profile_batch=0,  # Disable profiling for better performance
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(save_dir, 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=0.0001,
            verbose=1
        )
    ]
    
    # Train the model
    print("\nStarting training...")
    
    # Calculate steps
    steps_per_epoch = train_generator.samples // batch_size
    validation_steps = validation_generator.samples // batch_size
    
    # Use TensorFlow datasets directly if using Hugging Face
    if use_huggingface:
        history = model.fit(
            train_generator.dataset,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=validation_generator.dataset,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
    else:
        history = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
    
    # Save final model
    final_model_path = os.path.join(save_dir, 'final_model.h5')
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")
    
    # Print training summary
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
    print(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
    
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Cat/Dog Classification Model')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Path to data directory containing train folder (required if not using Hugging Face)')
    parser.add_argument('--use_huggingface', action='store_true',
                        help='Use Hugging Face cats_vs_dogs dataset instead of local data')
    parser.add_argument('--hf_dataset_name', type=str, default='microsoft/cats_vs_dogs',
                        help='Name of the Hugging Face dataset')
    parser.add_argument('--hf_cache_dir', type=str, default=None,
                        help='Directory to cache Hugging Face dataset')
    parser.add_argument('--model_type', type=str, default='basic',
                        choices=['basic', 'improved'],
                        help='Type of model to use')
    parser.add_argument('--epochs', type=int, default=25,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--img_size', type=int, nargs=2, default=[150, 150],
                        help='Image size (height width)')
    parser.add_argument('--validation_split', type=float, default=0.2,
                        help='Fraction of data for validation')
    parser.add_argument('--save_dir', type=str, default='models',
                        help='Directory to save trained model')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory to save TensorBoard logs (default: logs)')
    
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data_dir,
        model_type=args.model_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=tuple(args.img_size),
        validation_split=args.validation_split,
        save_dir=args.save_dir,
        use_huggingface=args.use_huggingface,
        hf_dataset_name=args.hf_dataset_name,
        hf_cache_dir=args.hf_cache_dir,
        log_dir=args.log_dir
    )


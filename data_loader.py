"""
Data loading and preprocessing utilities for Cat/Dog classification
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def create_data_generators(data_dir, img_size=(150, 150), batch_size=32, validation_split=0.2):
    """
    Create data generators for training and validation.
    
    Args:
        data_dir: Path to the directory containing 'train' folder
                 Expected structure: data_dir/train/cats/ and data_dir/train/dogs/
        img_size: Tuple of (height, width) for resizing images
        batch_size: Batch size for training
        validation_split: Fraction of data to use for validation
    
    Returns:
        train_generator, validation_generator
    """
    train_dir = os.path.join(data_dir, 'train')
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=validation_split
    )
    
    # Only rescaling for validation (no augmentation)
    validation_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    validation_generator = validation_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False
    )
    
    return train_generator, validation_generator


def create_test_generator(test_dir, img_size=(150, 150), batch_size=32):
    """
    Create data generator for test data.
    
    Args:
        test_dir: Path to the directory containing test images
                 Expected structure: test_dir/cats/ and test_dir/dogs/
        img_size: Tuple of (height, width) for resizing images
        batch_size: Batch size for testing
    
    Returns:
        test_generator
    """
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )
    
    return test_generator


def load_single_image(image_path, img_size=(150, 150)):
    """
    Load and preprocess a single image for prediction.
    
    Args:
        image_path: Path to the image file
        img_size: Tuple of (height, width) for resizing images
    
    Returns:
        Preprocessed image array ready for model prediction
    """
    from tensorflow.keras.preprocessing import image
    
    img = image.load_img(image_path, target_size=img_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Rescale to [0, 1]
    
    return img_array


def get_class_names():
    """
    Get the class names for the classification task.
    
    Returns:
        List of class names
    """
    return ['Cat', 'Dog']


def load_huggingface_dataset(dataset_name="microsoft/cats_vs_dogs", img_size=(150, 150), 
                             batch_size=32, validation_split=0.2, cache_dir=None):
    """
    Load and prepare the cats_vs_dogs dataset from Hugging Face.
    
    Args:
        dataset_name: Name of the Hugging Face dataset (default: "microsoft/cats_vs_dogs")
        img_size: Tuple of (height, width) for resizing images
        batch_size: Batch size for training
        validation_split: Fraction of data to use for validation
        cache_dir: Directory to cache the dataset (optional)
    
    Returns:
        train_dataset, validation_dataset, num_train_samples, num_val_samples
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' library is required to use Hugging Face datasets. "
            "Install it with: pip install datasets"
        )
    
    print(f"Loading dataset from Hugging Face: {dataset_name}")
    dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    
    # Get train split (Hugging Face datasets usually have 'train' split)
    if 'train' in dataset:
        train_data = dataset['train']
    else:
        # If no train split, use the first available split
        split_name = list(dataset.keys())[0]
        train_data = dataset[split_name]
    
    # Preprocess function
    def preprocess_image(example):
        """Preprocess a single example from the dataset."""
        image = example['image']
        # The dataset uses 'labels' (plural) not 'label'
        label = example.get('labels', example.get('label', 0))
        
        # Convert PIL image to numpy array, then to tensor
        if hasattr(image, 'convert'):
            # PIL Image
            image = np.array(image.convert('RGB'))
        else:
            # Already numpy array
            image = np.array(image)
        
        # Convert to tensor
        image = tf.convert_to_tensor(image)
        
        # Convert to float and normalize
        image = tf.cast(image, tf.float32) / 255.0
        
        # Resize image
        image = tf.image.resize(image, img_size)
        
        return {'image': image, 'labels': label}
    
    # Apply preprocessing
    print("Preprocessing images...")
    train_data = train_data.map(preprocess_image, batched=False, num_proc=1)
    
    # Split into train and validation
    dataset_size = len(train_data)
    val_size = int(dataset_size * validation_split)
    train_size = dataset_size - val_size
    
    # Shuffle and split
    train_data = train_data.shuffle(seed=42)
    train_dataset = train_data.select(range(train_size))
    val_dataset = train_data.select(range(train_size, dataset_size))
    
    # Convert to TensorFlow format
    def to_tf_dataset(hf_dataset, shuffle=True):
        """Convert Hugging Face dataset to TensorFlow dataset."""
        def generator():
            for example in hf_dataset:
                # The dataset uses 'labels' (plural) not 'label'
                # After preprocessing, it's stored as 'labels' in the dict
                label = example.get('labels', example.get('label', 0))
                yield example['image'], label
        
        tf_dataset = tf.data.Dataset.from_generator(
            generator,
            output_signature=(
                tf.TensorSpec(shape=(*img_size, 3), dtype=tf.float32),
                tf.TensorSpec(shape=(), dtype=tf.int64)
            )
        )
        
        if shuffle:
            tf_dataset = tf_dataset.shuffle(buffer_size=1000)
        
        tf_dataset = tf_dataset.batch(batch_size)
        tf_dataset = tf_dataset.prefetch(tf.data.AUTOTUNE)
        
        return tf_dataset
    
    train_tf_dataset = to_tf_dataset(train_dataset, shuffle=True)
    val_tf_dataset = to_tf_dataset(val_dataset, shuffle=False)
    
    print(f"Train samples: {train_size}")
    print(f"Validation samples: {val_size}")
    
    return train_tf_dataset, val_tf_dataset, train_size, val_size


def create_huggingface_data_generators(dataset_name="microsoft/cats_vs_dogs", 
                                       img_size=(150, 150), batch_size=32,
                                       validation_split=0.2, cache_dir=None):
    """
    Create data generators from Hugging Face dataset (wrapper for compatibility).
    
    This function returns TensorFlow datasets instead of Keras generators,
    but provides a similar interface.
    
    Args:
        dataset_name: Name of the Hugging Face dataset
        img_size: Tuple of (height, width) for resizing images
        batch_size: Batch size for training
        validation_split: Fraction of data to use for validation
        cache_dir: Directory to cache the dataset
    
    Returns:
        train_dataset, validation_dataset (TensorFlow datasets)
    """
    train_dataset, val_dataset, num_train, num_val = load_huggingface_dataset(
        dataset_name=dataset_name,
        img_size=img_size,
        batch_size=batch_size,
        validation_split=validation_split,
        cache_dir=cache_dir
    )
    
    # Create a simple wrapper to make it compatible with generator interface
    class DatasetWrapper:
        def __init__(self, dataset, num_samples):
            self.dataset = dataset
            self.samples = num_samples
            self.class_indices = {'cats': 0, 'dogs': 1}  # Standard mapping
        
        def __iter__(self):
            return iter(self.dataset)
    
    train_gen = DatasetWrapper(train_dataset, num_train)
    val_gen = DatasetWrapper(val_dataset, num_val)
    
    return train_gen, val_gen


if __name__ == "__main__":
    # Example usage
    print("Data loader utilities for Cat/Dog classification")
    print("Class names:", get_class_names())
    print("\nTo use Hugging Face dataset:")
    print("  from data_loader import load_huggingface_dataset")
    print("  train_ds, val_ds, n_train, n_val = load_huggingface_dataset()")


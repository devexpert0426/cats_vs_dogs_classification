"""
Script to download and organize the cats_vs_dogs dataset from Hugging Face locally
"""
import os
import argparse
from pathlib import Path
from PIL import Image


def download_cats_vs_dogs_dataset(output_dir='data', dataset_name='microsoft/cats_vs_dogs',
                                  train_split=0.8, cache_dir=None):
    """
    Download the cats_vs_dogs dataset from Hugging Face and organize it locally.
    
    Args:
        output_dir: Directory to save the dataset (default: 'data')
        dataset_name: Name of the Hugging Face dataset
        train_split: Fraction of data to use for training (rest for test)
        cache_dir: Directory to cache Hugging Face dataset (optional)
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' library is required. Install it with: pip install datasets"
        )
    
    print("="*60)
    print("Downloading Cats vs Dogs Dataset from Hugging Face")
    print("="*60)
    print(f"Dataset: {dataset_name}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Load dataset from Hugging Face
    print("Loading dataset from Hugging Face...")
    dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    
    # Get train split
    if 'train' in dataset:
        data = dataset['train']
    else:
        split_name = list(dataset.keys())[0]
        data = dataset[split_name]
        print(f"Using split: {split_name}")
    
    total_samples = len(data)
    print(f"Total samples: {total_samples}")
    
    # Calculate split sizes
    train_size = int(total_samples * train_split)
    test_size = total_samples - train_size
    
    print(f"Train samples: {train_size}")
    print(f"Test samples: {test_size}")
    print()
    
    # Create directory structure
    train_cats_dir = Path(output_dir) / 'train' / 'cats'
    train_dogs_dir = Path(output_dir) / 'train' / 'dogs'
    test_cats_dir = Path(output_dir) / 'test' / 'cats'
    test_dogs_dir = Path(output_dir) / 'test' / 'dogs'
    
    # Create directories
    for dir_path in [train_cats_dir, train_dogs_dir, test_cats_dir, test_dogs_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Class mapping (0 = cat, 1 = dog)
    class_names = ['cats', 'dogs']
    
    # Download and save images
    print("Downloading and saving images...")
    
    train_cat_count = 0
    train_dog_count = 0
    test_cat_count = 0
    test_dog_count = 0
    
    for idx, example in enumerate(data):
        image = example['image']
        # The dataset uses 'labels' (plural) not 'label'
        label = example.get('labels', example.get('label', 0))  # 0 = cat, 1 = dog
        
        # Determine if this is train or test
        is_train = idx < train_size
        
        # Determine class
        class_name = class_names[label]
        
        # Choose directory
        if is_train:
            if label == 0:  # cat
                save_dir = train_cats_dir
                train_cat_count += 1
                filename = f"cat_{train_cat_count:05d}.jpg"
            else:  # dog
                save_dir = train_dogs_dir
                train_dog_count += 1
                filename = f"dog_{train_dog_count:05d}.jpg"
        else:
            if label == 0:  # cat
                save_dir = test_cats_dir
                test_cat_count += 1
                filename = f"cat_{test_cat_count:05d}.jpg"
            else:  # dog
                save_dir = test_dogs_dir
                test_dog_count += 1
                filename = f"dog_{test_dog_count:05d}.jpg"
        
        # Save image
        image_path = save_dir / filename
        
        # Convert to RGB if needed and save
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image.save(image_path, 'JPEG', quality=95)
        
        # Progress indicator
        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1}/{total_samples} images...")
    
    print()
    print("="*60)
    print("Download Complete!")
    print("="*60)
    print(f"Train - Cats: {train_cat_count}")
    print(f"Train - Dogs: {train_dog_count}")
    print(f"Test - Cats: {test_cat_count}")
    print(f"Test - Dogs: {test_dog_count}")
    print()
    print(f"Dataset saved to: {os.path.abspath(output_dir)}")
    print()
    print("Directory structure:")
    print(f"  {output_dir}/")
    print(f"    train/")
    print(f"      cats/ ({train_cat_count} images)")
    print(f"      dogs/ ({train_dog_count} images)")
    print(f"    test/")
    print(f"      cats/ ({test_cat_count} images)")
    print(f"      dogs/ ({test_dog_count} images)")
    print()
    print("You can now train the model using:")
    print(f"  python train.py --data_dir {output_dir} --model_type improved --epochs 30")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Download cats_vs_dogs dataset from Hugging Face to local directory'
    )
    parser.add_argument('--output_dir', type=str, default='data',
                        help='Directory to save the dataset (default: data)')
    parser.add_argument('--dataset_name', type=str, default='microsoft/cats_vs_dogs',
                        help='Name of the Hugging Face dataset (default: microsoft/cats_vs_dogs)')
    parser.add_argument('--train_split', type=float, default=0.8,
                        help='Fraction of data for training (default: 0.8)')
    parser.add_argument('--cache_dir', type=str, default=None,
                        help='Directory to cache Hugging Face dataset (optional)')
    
    args = parser.parse_args()
    
    download_cats_vs_dogs_dataset(
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        train_split=args.train_split,
        cache_dir=args.cache_dir
    )


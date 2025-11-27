"""
Example script demonstrating how to use the Hugging Face cats_vs_dogs dataset
"""
from data_loader import load_huggingface_dataset, create_huggingface_data_generators

def main():
    print("="*60)
    print("Hugging Face Dataset Example")
    print("="*60)
    
    # Option 1: Load dataset directly
    print("\n1. Loading dataset directly...")
    train_ds, val_ds, n_train, n_val = load_huggingface_dataset(
        dataset_name="microsoft/cats_vs_dogs",
        img_size=(150, 150),
        batch_size=32,
        validation_split=0.2
    )
    
    print(f"Train samples: {n_train}")
    print(f"Validation samples: {n_val}")
    print(f"Train dataset type: {type(train_ds)}")
    print(f"Validation dataset type: {type(val_ds)}")
    
    # Option 2: Use the generator wrapper (compatible with train.py)
    print("\n2. Using generator wrapper...")
    train_gen, val_gen = create_huggingface_data_generators(
        dataset_name="microsoft/cats_vs_dogs",
        img_size=(150, 150),
        batch_size=32,
        validation_split=0.2
    )
    
    print(f"Train samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Classes: {train_gen.class_indices}")
    
    # Get a sample batch
    print("\n3. Getting a sample batch...")
    sample_batch = next(iter(train_gen.dataset))
    images, labels = sample_batch
    print(f"Batch images shape: {images.shape}")
    print(f"Batch labels shape: {labels.shape}")
    print(f"Sample labels: {labels.numpy()[:5]}")  # First 5 labels
    
    print("\n" + "="*60)
    print("Example completed successfully!")
    print("="*60)
    print("\nTo train with this dataset, run:")
    print("  python train.py --use_huggingface --model_type improved --epochs 30")

if __name__ == "__main__":
    main()


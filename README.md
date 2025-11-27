# Cat & Dog Classification using CNN

A deep learning project to classify images of cats and dogs using Convolutional Neural Networks (CNN) built with TensorFlow and Keras.

## Project Structure

```
CatDogDetection/
├── model.py              # CNN model architectures
├── data_loader.py        # Data loading and preprocessing utilities
├── train.py              # Training script
├── evaluate.py           # Model evaluation script
├── predict.py            # Prediction script for new images
├── download_dataset.py   # Script to download dataset from Hugging Face
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## Features

- **Two CNN Models**:
  - Basic CNN model with 4 convolutional blocks
  - Improved CNN model with batch normalization and data augmentation
  
- **Data Augmentation**: Automatic image augmentation during training to improve model generalization
- **Model Checkpointing**: Saves the best model during training
- **Early Stopping**: Prevents overfitting by stopping training when validation loss stops improving
- **Learning Rate Scheduling**: Automatically reduces learning rate when validation loss plateaus

## Installation

1. **Activate the virtual environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

## Data Preparation

You can use either local data or the Hugging Face `cats_vs_dogs` dataset.

### Option 1: Download Dataset Locally (Recommended)

Download the Hugging Face dataset to your local machine for faster training and offline use:

```bash
python download_dataset.py --output_dir data
```

This will:
- Download the `microsoft/cats_vs_dogs` dataset from Hugging Face
- Organize it into the proper directory structure
- Split it into train (80%) and test (20%) sets

**Custom options:**
```bash
python download_dataset.py \
    --output_dir data \
    --train_split 0.8 \
    --cache_dir ~/.cache/huggingface
```

After downloading, train with local data:
```bash
python train.py --data_dir data --model_type improved --epochs 30
```

### Option 2: Using Hugging Face Dataset Directly (No Download)

Use the Hugging Face dataset directly without downloading locally. The dataset will be cached automatically:

```bash
python train.py --use_huggingface --model_type improved --epochs 30
```

The dataset will be automatically downloaded and preprocessed. The training script will automatically split the data into training and validation sets.

### Option 3: Using Your Own Local Data

Organize your data in the following structure:

```
data/
├── train/
│   ├── cats/
│   │   ├── cat1.jpg
│   │   ├── cat2.jpg
│   │   └── ...
│   └── dogs/
│       ├── dog1.jpg
│       ├── dog2.jpg
│       └── ...
└── test/
    ├── cats/
    │   └── ...
    └── dogs/
        └── ...
```

The training script will automatically split the training data into training and validation sets.

## Usage

### 1. Train the Model

#### Using Hugging Face Dataset (Easiest)

**Basic model with Hugging Face dataset**:
```bash
python train.py --use_huggingface --model_type basic --epochs 25
```

**Improved model with Hugging Face dataset** (recommended):
```bash
python train.py --use_huggingface --model_type improved --epochs 30
```

**With custom Hugging Face dataset**:
```bash
python train.py \
    --use_huggingface \
    --hf_dataset_name microsoft/cats_vs_dogs \
    --model_type improved \
    --epochs 30 \
    --batch_size 32 \
    --img_size 150 150 \
    --validation_split 0.2 \
    --save_dir models
```

#### Using Local Data

**Basic model**:
```bash
python train.py --data_dir data --model_type basic --epochs 25
```

**Improved model** (recommended):
```bash
python train.py --data_dir data --model_type improved --epochs 30
```

**With custom parameters**:
```bash
python train.py \
    --data_dir data \
    --model_type improved \
    --epochs 30 \
    --batch_size 32 \
    --img_size 150 150 \
    --validation_split 0.2 \
    --save_dir models
```

**Arguments**:
- `--data_dir`: Path to data directory containing 'train' folder (required if not using Hugging Face)
- `--use_huggingface`: Use Hugging Face cats_vs_dogs dataset instead of local data
- `--hf_dataset_name`: Name of the Hugging Face dataset (default: 'microsoft/cats_vs_dogs')
- `--hf_cache_dir`: Directory to cache Hugging Face dataset (optional)
- `--model_type`: Type of model - 'basic' or 'improved' (default: 'basic')
- `--epochs`: Number of training epochs (default: 25)
- `--batch_size`: Batch size for training (default: 32)
- `--img_size`: Image size as height width (default: 150 150)
- `--validation_split`: Fraction of data for validation (default: 0.2)
- `--save_dir`: Directory to save trained model (default: 'models')
- `--log_dir`: Directory to save TensorBoard logs (default: 'logs')

The trained model will be saved in the `models/` directory:
- `best_model.h5`: Best model based on validation accuracy
- `final_model.h5`: Final model after all epochs

### 2. Evaluate the Model

Evaluate the model on test data:

```bash
python evaluate.py \
    --model_path models/best_model.h5 \
    --test_dir data/test
```

**Arguments**:
- `--model_path`: Path to the saved model file (required)
- `--test_dir`: Path to test data directory (default: 'data/test')
- `--img_size`: Image size as height width (default: 150 150)
- `--batch_size`: Batch size for evaluation (default: 32)

### 3. Predict on New Images

**Single image prediction**:
```bash
python predict.py \
    --model_path models/best_model.h5 \
    --image_path path/to/image.jpg
```

**Batch prediction** (predict all images in a directory):
```bash
python predict.py \
    --model_path models/best_model.h5 \
    --image_dir path/to/images/
```

**Arguments**:
- `--model_path`: Path to the saved model file (required)
- `--image_path`: Path to a single image file
- `--image_dir`: Path to directory containing images for batch prediction
- `--img_size`: Image size as height width (default: 150 150)
- `--no_display`: Do not display the image (for single image prediction)

## Model Architecture

### Basic CNN Model
- 4 Convolutional blocks (32, 64, 128, 128 filters)
- MaxPooling after each convolutional layer
- Dropout layer (0.5) for regularization
- Dense layer (512 neurons) with ReLU activation
- Output layer with softmax activation (2 classes)

### Improved CNN Model
- Data augmentation layers (random flip, rotation, zoom)
- 4 Convolutional blocks (32, 64, 128, 256 filters)
- Batch normalization after each convolutional layer
- MaxPooling after each convolutional layer
- Two dropout layers (0.5 and 0.3) for regularization
- Two dense layers (512 and 256 neurons) with ReLU activation
- Output layer with softmax activation (2 classes)

## Monitoring Training with TensorBoard

The training script automatically logs metrics to TensorBoard for real-time monitoring. TensorBoard provides visualizations of:

- **Training and validation loss/accuracy** over time
- **Model graph** (computation graph)
- **Weight histograms** for each layer
- **Learning rate** changes

### Using TensorBoard

**1. Start training** (TensorBoard logging is enabled by default):
```bash
python train.py --data_dir data --model_type improved --epochs 30
```

**2. In a separate terminal, start TensorBoard**:
```bash
# Activate virtual environment
source .venv/bin/activate

# Start TensorBoard (default log directory is 'logs')
tensorboard --logdir logs

# Or specify a custom log directory
tensorboard --logdir /path/to/logs
```

**3. Open TensorBoard in your browser**:
- TensorBoard will be available at: `http://localhost:6006`
- Or if running on a remote server, use port forwarding:
  ```bash
  ssh -L 6006:localhost:6006 user@remote-server
  ```

**4. View metrics**:
- Navigate to the **SCALARS** tab to see loss and accuracy curves
- Navigate to the **GRAPHS** tab to visualize the model architecture
- Navigate to the **HISTOGRAMS** tab to see weight distributions

**Custom log directory**:
```bash
python train.py --data_dir data --log_dir my_logs --model_type improved --epochs 30
tensorboard --logdir my_logs
```

## Tips for Better Results

1. **More Data**: Use a larger dataset for better generalization
2. **Data Augmentation**: The improved model includes data augmentation which helps with overfitting
3. **Transfer Learning**: Consider using pre-trained models (VGG16, ResNet, etc.) for better accuracy
4. **Hyperparameter Tuning**: Experiment with learning rates, batch sizes, and model architectures
5. **Image Size**: Larger images (e.g., 224x224) may improve accuracy but require more memory
6. **Monitor Training**: Use TensorBoard to track training progress and detect overfitting early

## Example Workflow

### Download Dataset and Train (Recommended)

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Install dependencies (if not already installed)
pip install -r requirements.txt

# 3. Download the dataset locally
python download_dataset.py --output_dir data

# 4. Train the model (TensorBoard logging enabled by default)
python train.py --data_dir data --model_type improved --epochs 30

# 5. (Optional) Monitor training with TensorBoard in a separate terminal
# tensorboard --logdir logs

# 6. Evaluate on test set
python evaluate.py --model_path models/best_model.h5 --test_dir data/test

# 7. Predict on a new image
python predict.py --model_path models/best_model.h5 --image_path my_cat.jpg
```

### Using Hugging Face Dataset Directly (No Download)

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Install dependencies (if not already installed)
pip install -r requirements.txt

# 3. Train the model using Hugging Face dataset (downloads automatically)
python train.py --use_huggingface --model_type improved --epochs 30

# 4. Predict on a new image
python predict.py --model_path models/best_model.h5 --image_path my_cat.jpg
```

### Using Your Own Local Data

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Train the model
python train.py --data_dir data --model_type improved --epochs 30

# 3. Evaluate on test set
python evaluate.py --model_path models/best_model.h5 --test_dir data/test

# 4. Predict on a new image
python predict.py --model_path models/best_model.h5 --image_path my_cat.jpg
```

## Requirements

- Python 3.8+
- TensorFlow 2.10+
- Keras 2.10+
- NumPy
- Matplotlib
- scikit-learn
- Pillow

## License

This project is open source and available for educational purposes.


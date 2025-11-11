# AEVGG19: Attention-Enhanced VGG19 for Image Classification

##  Project Introduction

AEVGG19 (Attention-Enhanced VGG19) is an image classification network that incorporates attention mechanisms to improve classification performance. By fusing the features of the original image and the saliency map, the network can effectively enhance the classification accuracy on multiple datasets.

##  Program Logic

### 1. Overall Architecture
AEVGG19 adopts a dual-branch network structure:
- **Main Branch**: handles the original image and extracts features based on VGG19
- **Auxiliary Branch**: handles the normalized saliency map and extracts attention features
- **Feature Fusion**: fuses the features of the two branches through multiplication
- **Classifier**: performs classification prediction based on the fused features

### 2. Key Components

#### 2.1 Saliency Map Generation
- uses the model in `imagematting.py` to generate saliency maps
- normalizes the saliency maps using Z-Score normalization
- dynamically adjusts the normalization parameters based on the foreground area ratio

#### 2.2 Data Augmentation
- resizes images to 224x224
- randomly flipses images horizontally
- randomly rotates images
- randomly adjusts image brightness

#### 2.3 Network Structure
- Main Branch: VGG19 (excluding the top layer classifier)
- Auxilliary Branch: lightweight CNN
- Feature Enhancement Layer: fuses the features of the two branches through multiplication
- Classifier: fully connected layer + Dropout + Softmax

##  Environment Requirements

###  Hardware Requirements
- GPU: recommended NVIDIA GPU (8GB VRAM or higher)
- RAM: 16GB RAM or higher
- Storage: at least 10GB available space (for storing models and datasets)

###  Software Requirements
- Python 3.12
- TensorFlow 2.6.0+
- OpenCV
- NumPy
- Matplotlib
- scikit-learn
- seaborn

##  Installation Guide

1. Clone the repository
```bash
git clone [repository-url]
cd AEVGG19
```
2. Create and activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows
```
3. Install dependencies
```bash
pip install -r requirements.txt
```
##  Data Preparation

1. Dataset Structure
```
data/
├── train/
│   ├── class1/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   ├── class2/
│   └── ...
└── validation/
    ├── class1/
    ├── class2/
    └── ...
```
2. Dataset Requirements
- Image format: JPG or PNG
- Recommended resolution: 224x224 or higher
- Training and validation set ratio: 8:2 (recommended)

##  Usage

### 1. Train the Model
```bash
python src/aevgg19.py
```
### 2. Main Parameters Configuration
In `aevgg19.py`, you can modify the following parameters:
- `data_dir`: training data directory
- `test_dir`: validation data directory
- `batch_size`: batch size (default 32)
- `image_size`: image size (default 224x224)
- `epochs`: number of training epochs
- `learning_rate`: learning rate

##  Execution Results

- `vgg19_with_saliency_double_flowers.h5`: trained model weights
- Training process accuracy and loss curves
- Confusion matrix and classification report

##  Visualization

During training, the following visualization results will be generated:
1. Training/validation accuracy curves
2. Training/validation loss curves
3. Confusion matrix
4. Classification report (precision, recall, F1-score)

# Traffic Sign Recognition – From Scratch AI Project

This project implements a complete traffic sign recognition system **from scratch**, without using deep learning frameworks such as TensorFlow or PyTorch.  
It demonstrates core AI and Computer Vision concepts including convolution, pooling, feature extraction, data augmentation, and neural network training.

---

## Overview
The goal of this project is to classify traffic signs into **10 different classes** using grayscale image processing and handcrafted CNN-style feature extraction.

The pipeline includes:
- Image preprocessing & binarization
- Data augmentation
- Convolution & max-pooling (manually implemented)
- Feature normalization
- Fully connected neural network
- Softmax classification

---

## Traffic Sign Classes
| Class ID | Description |
|--------|-------------|
| 0 | All Directions |
| 1 | Closed Road |
| 2 | To the Right |
| 3 | To the Left |
| 4 | Keep Straight |
| 5 | Turn Right |
| 6 | Turn Left |
| 7 | U-Turn |
| 8 | Pass to the Right |
| 9 | Pass to the Left |

---

## Technologies Used
- Python
- NumPy
- Pillow (PIL)
- Manual implementation of:
  - Convolution kernels
  - ReLU activation
  - Max pooling
  - Softmax classifier
  - Backpropagation

---

## Dataset & Augmentation
The project starts from a **single image per class** and generates up to **1000 samples per class** using:

- Rotation (fixed & random)
- Scaling
- Shifting (horizontal & vertical)
- Gaussian noise

All augmented images are stored in:

---

## Feature Extraction
Each image is processed using multiple handcrafted kernels such as:
- Edge detectors
- Sobel filters
- Laplacian filters
- Gaussian blur
- Sharpening kernels

Two convolution + pooling stages are applied per kernel, and features are concatenated and normalized.

---

## Neural Network Architecture
- Input: Extracted feature vector
- Hidden Layer: 128 neurons (ReLU)
- Output Layer: 10 neurons (Softmax)
- Loss: Cross-entropy
- Optimization: Gradient Descent with learning rate decay
- Optional L2 regularization

---

## How to Run

### 1️⃣ Generate augmented images
```python
makeversions()
2️⃣ Train the model
train()
This will save the trained model as:
model.npz
3️⃣ Test the model

Place test images inside a folder named:
./1000
Then run:
test()
Results

The model outputs:

Predicted class

Confidence score

Overall accuracy on the test set

Accuracy depends on image quality and augmentation diversity.
Future Improvements

Replace handcrafted kernels with learnable filters

Add batch training

Visualize feature maps

Extend to more traffic sign classes

Convert to a full CNN using PyTorch or TensorFlow

Author

Hosam Aljamal
Computer Engineering Student
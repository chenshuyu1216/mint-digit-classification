# MNIST Digit Classification

A deep learning project to classify handwritten digits using the MNIST dataset.

## Project Structure

```text
mnist-digit-classification/
├── data/           # Dataset files
├── notebooks/      # Jupyter notebooks for exploration
├── src/            # Training and utility scripts
├── models/         # Saved model files
├── results/        # Evaluation results and plots
├── requirements.txt
└── README.md
```

## Model

- Framework: TensorFlow / Keras
- Dataset: MNIST
- Task: Handwritten digit classification, 10 classes
- Model type: Convolutional Neural Network (CNN)
- Test accuracy: 0.9880

## Results

Example prediction:

![Prediction example](results/prediction_example.png)

## Setup
```bash
pip install -r requirements.txt
```

## Usage

Run the training script:
```bash
python src/train.py
```
Or open the notebook:
notebooks/mnist_digit_classification.ipynb

## What I Learned

- How to build a basic CNN for image classification
- How to normalize image data before training
- How to train and evaluate a TensorFlow/Keras model
- How to organize an AI project for GitHub

## Author

Chenshuyu — AI Student, Xiamen University Malaysia

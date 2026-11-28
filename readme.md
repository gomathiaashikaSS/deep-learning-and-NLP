# Week 4 Assessment – Machine Learning, NLP and Transformers

## Project Overview

This project covers four important areas of machine learning and artificial intelligence:

1. Neural Network Fundamentals using NumPy
2. PyTorch Training Pipeline
3. Classical NLP and Word Embeddings
4. Transformers, DistilBERT Fine-tuning and FastAPI Deployment

The main objective is to build, train, evaluate, compare and deploy machine learning and NLP models using Python.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Gensim
- Hugging Face Transformers
- DistilBERT
- FastAPI
- Uvicorn
- TF-IDF
- Logistic Regression

## Project Structure

```text
week4_assessment/
│
├── data/
│   └── customer_reviews.csv
│
├── saved_model/
│   └── Fine-tuned DistilBERT model files
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── comparison.csv
│
├── task1.py
├── task2.py
├── task3.py
├── task4.py
├── app.py
├── requirements.txt
└── README.md
```

## Task 1 – Neural Network Fundamentals

### Objectives

- Implement a neural network using NumPy.
- Solve the XOR problem using a 2-4-1 neural network.
- Implement ReLU, Sigmoid and Softmax activation functions.
- Implement Mean Squared Error and Cross-Entropy loss.
- Calculate gradients manually using the chain rule.
- Verify gradients using PyTorch Autograd.
- Compare different learning rates using loss curves.
- Understand Dropout, Batch Normalization and Early Stopping.

### Expected Output

- XOR predictions
- Activation function results
- Manual and automatic gradient calculations
- Loss curves for different learning rates

## Task 2 – PyTorch Training Pipeline

### Objectives

- Load the Breast Cancer dataset.
- Perform feature scaling.
- Create a custom PyTorch Dataset class.
- Create training and validation Data
# Lab 4 - Neural Networks

## Overview

This repository contains Lab 4 work on neural networks using PyTorch.

The lab consists of two parts:

### Day 1 - Regression
A small MLP regressor is trained on the California Housing dataset and compared against a manually implemented NumPy linear regression model using gradient descent.

The workflow includes:
- train/test splitting
- feature standardization
- PyTorch MLP regression
- full-batch training
- test MSE evaluation
- comparison with manual NumPy gradient descent

### Day 2 - Classification
A Fashion-MNIST classifier is trained using a PyTorch MLP.

The workflow includes:
- train/validation/test data loaders
- mini-batch training
- validation accuracy tracking
- patience-based early stopping
- test accuracy evaluation
- confusion matrix analysis

## Project Structure

- `train.py` - reusable training functions
- `stage_a_regression.py` - California Housing preprocessing and regression model
- `stage_b_classification.py` - Fashion-MNIST loaders and classifier
- `day1_regression_starter.ipynb` - Day 1 regression notebook
- `day2_classification_starter.ipynb` - Day 2 classification notebook
- `requirements.txt` - Python dependencies

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Lab

Open the notebooks in Jupyter or VS Code and run all cells from top to bottom.

Run Day 1 first:

```text
day1_regression_starter.ipynb
```

Then run Day 2:

```text
day2_classification_starter.ipynb
```

Fashion-MNIST is downloaded automatically if it is not already cached.

## Results

### Day 1
The PyTorch MLP achieved a lower test MSE than the manually implemented NumPy linear model.

### Day 2
The Fashion-MNIST classifier achieved approximately 87-89% test accuracy. Validation tracking and patience-based early stopping were used to reduce overfitting.

## Notes

The `data/` directory and Python cache files are excluded from Git using `.gitignore`.
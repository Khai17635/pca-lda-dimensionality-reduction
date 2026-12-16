# Dimensionality Reduction with PCA and LDA 

Practice notebook covering dimensionality reduction using **Principal Component Analysis (PCA)** and **Linear Discriminant Analysis (LDA)** on built-in `scikit-learn` datasets (`Iris`, `Wine`, and `Digits`), combined with clustering (`K-Means`) and classification (`Logistic Regression`).

## Contents

- **PCA on Wine Dataset**: Standardizes features, computes explained and cumulative variance ratios, plots the scree plot, and determines the number of principal components needed to retain at least 95% variance.
- **2D & 3D PCA on Iris Dataset**: Reduces dimensionality from 4 to 2 and 3 components, visualizes projections in 2D and 3D space, and compares retained variance.
- **LDA on Wine Dataset**: Reduces dimensionality from 13 features to discriminant components and inspects class-discriminative variance ratios.
- **PCA + K-Means on Digits Dataset**: Projects data to 2 principal components, clusters with K-Means, visualizes clusters against ground-truth labels, and evaluates clustering accuracy.
- **LDA + Logistic Regression on Digits Dataset**: Reduces dimensionality to 9 components with LDA and compares `Logistic Regression` accuracy against the unreduced feature space.

## Setup & Usage

1. Open the notebook in **Google Colab** or a local Python environment.
2. Ensure the required packages are installed:

```bash
pip install numpy matplotlib scipy scikit-learn

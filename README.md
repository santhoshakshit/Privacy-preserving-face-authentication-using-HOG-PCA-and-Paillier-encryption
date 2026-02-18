# Secure Face Authentication System

This project implements a privacy-preserving face authentication system using:

- HOG feature extraction
- PCA dimensionality reduction
- Cosine similarity
- Paillier partially homomorphic encryption

## Folder Structure

- dataset/ → ORL dataset (40 subjects)
- hog_pca.py → Feature extraction
- register.py → Registration
- authenticate.py → Plain & Encrypted authentication
- experiment.py → Evaluation
- runtime_test.py → Performance testing
- live_demo.py → Live webcam demo

## Installation

Install dependencies:

pip install -r requirements.txt

## Run Live Demo

python live_demo.py

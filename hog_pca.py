import cv2
import numpy as np
from sklearn.decomposition import PCA

hog = cv2.HOGDescriptor()

def extract_hog(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (128, 128))
    features = hog.compute(resized)
    return features.flatten()

def apply_pca(feature_matrix, n_components=3):
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(feature_matrix)
    return reduced, pca

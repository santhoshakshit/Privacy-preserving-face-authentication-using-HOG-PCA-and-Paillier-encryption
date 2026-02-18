import os
import numpy as np
from hog_pca import extract_hog, apply_pca

def register_faces(dataset_path):
    features = []
    labels = []

    for person in sorted(os.listdir(dataset_path)):
        person_path = os.path.join(dataset_path, person)
        images = sorted(os.listdir(person_path))

        # 70% training (first 7 images)
        train_images = images[:7]

        for img in train_images:
            img_path = os.path.join(person_path, img)

            hog_vec = extract_hog(img_path)
            features.append(hog_vec)
            labels.append(person)

    # PCA with reasonable dimension
    reduced, pca_model = apply_pca(features, n_components=15)

    # Normalize
    normalized = []
    for vec in reduced:
        normalized.append(vec / np.linalg.norm(vec))

    return normalized, labels, pca_model

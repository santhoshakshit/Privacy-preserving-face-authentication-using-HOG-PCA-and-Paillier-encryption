import os
import numpy as np
from register import register_faces
from hog_pca import extract_hog
from similarity import cosine_similarity
from evaluation import compute_metrics

dataset_path = "dataset"

database_vectors, labels, pca_model = register_faces(dataset_path)

results = []

for person in sorted(os.listdir(dataset_path)):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    images = sorted(os.listdir(person_path))
    test_images = images[7:]  # last 3 images

    for img in test_images:
        img_path = os.path.join(person_path, img)

        # Extract features manually
        hog_vec = extract_hog(img_path)
        reduced = pca_model.transform([hog_vec])[0]
        reduced = reduced / np.linalg.norm(reduced)

        # Compare against all database vectors
        scores = []
        for vec in database_vectors:
            score = cosine_similarity(reduced, vec)
            scores.append(score)

        max_score = max(scores)
        index = scores.index(max_score)
        predicted_person = labels[index]

        threshold = 0.7

        # Genuine trial
        if person == predicted_person and max_score >= threshold:
            results.append((1, 1))  # TP
        elif person == predicted_person and max_score < threshold:
            results.append((1, 0))  # FN
        elif person != predicted_person and max_score >= threshold:
            results.append((0, 1))  # FP
        else:
            results.append((0, 0))  # TN

tpr, tnr, gm = compute_metrics(results)

print("TPR:", tpr)
print("TNR:", tnr)
print("GM:", gm)

import os
import time
from register import register_faces
from authenticate import authenticate_plain, authenticate
from paillier_crypto import generate_keys

dataset_path = "dataset"

database_vectors, labels, pca_model = register_faces(dataset_path)

# Reduce database to first 5 persons only
reduced_vectors = []
reduced_labels = []

unique_people = sorted(list(set(labels)))[:3]

for vec, label in zip(database_vectors, labels):
    if label in unique_people:
        reduced_vectors.append(vec)
        reduced_labels.append(label)

database_vectors = reduced_vectors
labels = reduced_labels

# Generate keys ONCE
public_key, private_key = generate_keys()

plain_times = []
encrypted_times = []

count = 0
max_tests = 5   # keep small for runtime

for person in sorted(os.listdir(dataset_path)):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    images = sorted(os.listdir(person_path))
    test_images = images[7:]

    for img in test_images:
        img_path = os.path.join(person_path, img)

        # Plain runtime
        start = time.time()
        authenticate_plain(
            img_path,
            database_vectors,
            labels,
            pca_model
        )
        plain_times.append(time.time() - start)

        # Encrypted runtime
        start = time.time()
        authenticate(
            img_path,
            database_vectors,
            labels,
            pca_model,
            public_key,
            private_key
        )
        encrypted_times.append(time.time() - start)

        count += 1
        if count >= max_tests:
            break

    if count >= max_tests:
        break

avg_plain = sum(plain_times) / len(plain_times)
avg_encrypted = sum(encrypted_times) / len(encrypted_times)

print("Average Plain Time:", avg_plain)
print("Average Encrypted Time:", avg_encrypted)
print("Overhead Factor:", avg_encrypted / avg_plain)

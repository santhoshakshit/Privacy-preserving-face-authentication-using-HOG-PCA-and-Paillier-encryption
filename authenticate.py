from hog_pca import extract_hog
from similarity import encrypted_dot_product, cosine_similarity
from paillier_crypto import encrypt_vector, decrypt_value
import numpy as np


# 🔐 Encrypted Authentication (keys passed externally)
def authenticate(query_image, database_vectors, labels, pca_model,
                 public_key, private_key, threshold=0.8):

    # -------- CLIENT SIDE --------
    query_hog = extract_hog(query_image)
    query_reduced = pca_model.transform([query_hog])[0]
    query_reduced = query_reduced / np.linalg.norm(query_reduced)

    # Encrypt query vector
    encrypted_query = encrypt_vector(public_key, query_reduced)

    # -------- SERVER SIDE --------
    encrypted_scores = []

    for vec in database_vectors:
        enc_score = encrypted_dot_product(encrypted_query, vec)
        encrypted_scores.append(enc_score)

    # -------- CLIENT SIDE --------
    decrypted_scores = [
        decrypt_value(private_key, enc_score)
        for enc_score in encrypted_scores
    ]

    max_score = max(decrypted_scores)
    index = decrypted_scores.index(max_score)

    if max_score > threshold:
        return True, labels[index], max_score
    else:
        return False, None, max_score


# 🔓 Plain Authentication
def authenticate_plain(query_image, database_vectors, labels, pca_model,
                       threshold=0.8):

    query_hog = extract_hog(query_image)
    query_reduced = pca_model.transform([query_hog])[0]
    query_reduced = query_reduced / np.linalg.norm(query_reduced)

    scores = []

    for vec in database_vectors:
        score = cosine_similarity(query_reduced, vec)
        scores.append(score)

    max_score = max(scores)
    index = scores.index(max_score)

    if max_score > threshold:
        return True, labels[index], max_score
    else:
        return False, None, max_score

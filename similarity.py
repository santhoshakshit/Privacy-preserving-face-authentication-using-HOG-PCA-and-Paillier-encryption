import numpy as np

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (
        np.linalg.norm(vec1) * np.linalg.norm(vec2)
    )
def encrypted_dot_product(encrypted_vec, plain_vec):
    result = 0
    for enc_val, plain_val in zip(encrypted_vec, plain_vec):
        result += enc_val * plain_val
    return result

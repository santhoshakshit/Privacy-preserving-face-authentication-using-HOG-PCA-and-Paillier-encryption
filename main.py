from register import register_faces
from authenticate import authenticate, authenticate_plain
import time

# Register database
database_vectors, labels, pca_model = register_faces("dataset")

# Choose test image
query_path = "image.png"   # change if needed

# -------- Plain Authentication --------
start = time.time()
result_plain, person_plain, score_plain = authenticate_plain(
    query_path,
    database_vectors,
    labels,
    pca_model
)
end = time.time()

print("---- Plain ----")
print("Match:", result_plain)
print("Person:", person_plain)
print("Score:", score_plain)
print("Time:", end - start)


# -------- Encrypted Authentication --------
start = time.time()
result_enc, person_enc, score_enc = authenticate(
    query_path,
    database_vectors,
    labels,
    pca_model
)
end = time.time()

print("\n---- Encrypted ----")
print("Match:", result_enc)
print("Person:", person_enc)
print("Score:", score_enc)
print("Time:", end - start)

import cv2
import time
import numpy as np
from register import register_faces
from authenticate import authenticate_plain, authenticate
from paillier_crypto import generate_keys
from hog_pca import extract_hog

# --------------------------------------------------
# 1️⃣ Train PCA using ORL dataset (ONLY for PCA model)
# --------------------------------------------------
dataset_path = "dataset"
_, _, pca_model = register_faces(dataset_path)

# --------------------------------------------------
# 2️⃣ Live database (initially empty)
# --------------------------------------------------
live_vectors = []
live_labels = []

# Generate encryption keys once
public_key, private_key = generate_keys()


# --------------------------------------------------
# Camera capture (3-second auto capture)
# --------------------------------------------------
def capture_image():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return None

    print("Look at camera. Capturing in 3 seconds...")
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        elapsed = int(time.time() - start_time)
        countdown = 3 - elapsed

        display = frame.copy()

        if countdown > 0:
            cv2.putText(display,
                        f"Capturing in {countdown}",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)
        else:
            cv2.putText(display,
                        "Captured!",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2)

        cv2.imshow("Live Camera", display)

        if elapsed >= 3:
            img = frame.copy()
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            img = None
            break

    cap.release()
    cv2.destroyAllWindows()
    return img


# --------------------------------------------------
# Register Live User
# --------------------------------------------------
def register_live_user(name):
    global live_vectors, live_labels

    img = capture_image()
    if img is None:
        print("Registration cancelled.")
        return

    temp_path = "temp.jpg"
    cv2.imwrite(temp_path, img)

    hog_vec = extract_hog(temp_path)
    reduced = pca_model.transform([hog_vec])[0]
    reduced = reduced / np.linalg.norm(reduced)

    live_vectors.append(reduced)
    live_labels.append(name)

    print(f"{name} registered successfully.")
    print(f"Total registered users: {len(live_labels)}")


# --------------------------------------------------
# Authenticate Live User
# --------------------------------------------------
def authenticate_live():
    if len(live_vectors) == 0:
        print("No users registered yet.")
        return

    img = capture_image()
    if img is None:
        print("Authentication cancelled.")
        return

    temp_path = "temp.jpg"
    cv2.imwrite(temp_path, img)

    threshold = 0.8

    # -------- Plain Mode --------
    start = time.time()
    result_plain, person_plain, score_plain = authenticate_plain(
        temp_path,
        live_vectors,
        live_labels,
        pca_model,
        threshold
    )
    plain_time = time.time() - start

    # -------- Encrypted Mode --------
    start = time.time()
    result_enc, person_enc, score_enc = authenticate(
        temp_path,
        live_vectors,
        live_labels,
        pca_model,
        public_key,
        private_key,
        threshold
    )
    enc_time = time.time() - start

    print("\n--- RESULTS ---")

    print("\nPlain Mode:")
    print("Match:", result_plain)
    print("Person:", person_plain)
    print("Score:", score_plain)
    print("Time:", plain_time)

    print("\nEncrypted Mode:")
    print("Match:", result_enc)
    print("Person:", person_enc)
    print("Score:", score_enc)
    print("Time:", enc_time)

    print("----------------\n")


# --------------------------------------------------
# CLI Menu
# --------------------------------------------------
while True:
    print("\n===== Secure Face Authentication =====")
    print("1 - Register New Person")
    print("2 - Authenticate")
    print("3 - Exit")

    choice = input("Select option: ")

    if choice == "1":
        name = input("Enter person name: ")
        register_live_user(name)

    elif choice == "2":
        authenticate_live()

    elif choice == "3":
        break

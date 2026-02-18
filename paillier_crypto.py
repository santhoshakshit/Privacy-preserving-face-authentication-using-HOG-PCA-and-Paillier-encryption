from phe import paillier

def generate_keys():
    public_key, private_key = paillier.generate_paillier_keypair()
    return public_key, private_key

def encrypt_vector(public_key, vector):
    return [public_key.encrypt(float(x)) for x in vector]

def decrypt_value(private_key, encrypted_value):
    return private_key.decrypt(encrypted_value)

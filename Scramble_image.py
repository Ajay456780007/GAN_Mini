from glob import glob
import cv2
import json
import hashlib
import secrets
import numpy as np


def biometric_seed(biometric_image_path):
    img = cv2.imread(biometric_image_path)

    if img is None:
        raise Exception("Cannot load biometric image.")

    img_bytes = img.tobytes()

    sha = hashlib.sha256(img_bytes).digest()

    # Take first 8 bytes -> 64-bit integer
    seed = int.from_bytes(sha[:8], "big")

    return seed


def random_seed():
    return secrets.randbits(64)


def random_indices(seed, length):
    rng = np.random.default_rng(seed)

    return rng.permutation(length)


def scramble_plane(bitplane, seed1, seed2):
    flat = bitplane.flatten()

    length = flat.size

    RS = random_indices(seed1, length)
    RD = random_indices(seed2, length)

    scrambled = flat.copy()

    for i in range(length):
        a = RS[i]
        b = RD[i]

        scrambled[a], scrambled[b] = scrambled[b], scrambled[a]

    return scrambled.reshape(bitplane.shape)


def descramble_plane(bitplane, seed1, seed2):
    flat = bitplane.flatten()

    length = flat.size

    RS = random_indices(seed1, length)
    RD = random_indices(seed2, length)

    restored = flat.copy()

    for i in reversed(range(length)):
        a = RS[i]
        b = RD[i]

        restored[a], restored[b] = restored[b], restored[a]

    return restored.reshape(bitplane.shape)


def bit_planes(image):
    planes = []

    for i in range(8):
        planes.append(((image >> i) & 1).astype(np.uint8))

    return planes


def reconstruct(planes):
    image = np.zeros_like(planes[0], dtype=np.uint8)

    for i in range(8):
        image |= (planes[i] << i)

    return image


def encrypt_image(image_path, biometric_path, key_file="key.json"):
    image = image_path

    if image is None:
        raise Exception("Image not found.")

    seed1 = biometric_seed(biometric_path)

    seed2 = random_seed()

    planes = bit_planes(image)

    encrypted_planes = []

    for i in range(8):
        encrypted_planes.append(scramble_plane(planes[i], seed1 + i, seed2 + i))

    encrypted = reconstruct(encrypted_planes)

    # cv2.imwrite(output_image, encrypted)

    key = {

        "random_seed": int(seed2)

    }

    with open(key_file, "w") as f:

        json.dump(key, f)

    print("Encrypted Image Saved")

    print("Key Saved")

    return encrypted


def decrypt_image(encrypted_path, biometric_path, key_file="key.json"):
    if isinstance(encrypted_path, np.ndarray):
        if len(encrypted_path.shape) == 3:
            encrypted = cv2.cvtColor(encrypted_path, cv2.COLOR_BGR2GRAY)
        else:
            encrypted = encrypted_path
    else:
        encrypted = cv2.imread(encrypted_path, cv2.IMREAD_GRAYSCALE)

    if encrypted is None:
        raise Exception("Encrypted image not found.")

    with open(key_file, "r") as f:

        key = json.load(f)

    seed2 = key["random_seed"]

    seed1 = biometric_seed(biometric_path)

    planes = bit_planes(encrypted)

    recovered_planes = []

    for i in range(8):
        recovered_planes.append(descramble_plane(planes[i], seed1 + i, seed2 + i))

    recovered = reconstruct(recovered_planes)

    # cv2.imwrite(output_image, recovered)

    print("Recovered Image Saved")

    return recovered


finger_path = "Dataset/SOCOFing/Real"
bio1 = glob(finger_path + '/*.BMP')


def get_biometric(id):
    file = bio1[id]
    return file


def Scramble_Image_bio(img, id):
    # m = np.load("data_loader/Face_Forensics/Gan_gen_images.npy")
    #
    # encrypted_image = []
    # for i in range(len(m.shape[0])):
    output_image = encrypt_image(image_path=img, biometric_path=get_biometric(id), key_file="Keys/key.json")

    # encrypted_image.append(output_image)

    # np.save("data_loader/Face_Forensics/Encrypted_images.npy", np.array(encrypted_image))
    return output_image


#

def Descramble_Image_bio(img, id):
    # m = np.load("data_loader/Face_Forensics/Encrypted_images.npy")
    #
    # decrypted_image = []
    # for i in range(len(m.shape[0])):
    dec_image = decrypt_image(encrypted_path=img, biometric_path=get_biometric(id), key_file="Keys/key.json", )

    # decrypted_image.append(dec_image)

    # np.save("data_loader/Face_Forensics/Decrypted_images.npy", np.array(decrypted_image))
    return dec_image

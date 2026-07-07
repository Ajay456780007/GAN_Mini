import numpy as np
import pandas as pd
import os
import cv2
from Sub_Functions.Features import Features
from Sub_Functions.GAN import GAN
from keras.models import load_model
from W_NET.W_net import Proposed_model
from sklearn.model_selection import train_test_split
from termcolor import cprint


def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)

    frames_added = []

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, (224, 224))
        frames_added.append(frame)

    cap.release()

    return np.array(frames_added)


def Read_data(DB):
    if DB == "Face_Forensics":

        base_path = "Dataset/Dataset11/FaceForensics++_C23/original/"

        complete_frames = []

        listed = os.listdir(base_path)

        combined_paths = [os.path.join(base_path, j) for j in listed][:4]

        cprint(f"[📌]Extracting frames from the Videos for {DB} Dataset....", color="green", on_color="on_grey", attrs=["bold"])
        for vid_path in combined_paths:
            extracted_frames = extract_frames(vid_path)

            complete_frames.extend(extracted_frames)
        cprint("Extracting Features from Resent101...",color="yellow",on_color="on_grey",attrs=["bold"])
        try:
            noise_feat = np.load(f"data_loader/{DB}/Resnet_Features.npy")
        except:
            noise_feat = []
            for img in complete_frames:
                F = Features(img)
                Resnet_feat = F.Resnet_101_features()
                noise_feat.append(Resnet_feat)

            os.makedirs(f"data_loader/{DB}/", exist_ok=True)
            np.save(f"data_loader/{DB}/Resnet_Features.npy", np.array(noise_feat))

        os.makedirs(f"data_loader/{DB}/", exist_ok=True)
        np.save(f"data_loader/{DB}/Complete_frames.npy", np.array(complete_frames))

    if DB == "Celeb_DF":

        base_path = "Dataset/Dataset22/Celeb_real/"

        complete_frames = []

        listed = os.listdir(base_path)

        combined_paths = [os.path.join(base_path, j) for j in listed][:4]
        cprint(f"[📌]Extracting frames from the Videos for {DB} Dataset....", color="green", on_color="on_grey", attrs=["bold"])
        for vid_path in combined_paths:
            extracted_frames = extract_frames(vid_path)

            complete_frames.extend(extracted_frames)

        cprint("Extracting Features from Resent101...",color="yellow",on_color="on_grey",attrs=["bold"])
        try:
            noise_feat = np.load(f"data_loader/{DB}/Resnet_Features.npy")
        except:
            noise_feat = []
            for img in complete_frames:
                F = Features(img)
                Resnet_feat = F.Resnet_101_features()
                noise_feat.append(Resnet_feat)

            os.makedirs(f"data_loader/{DB}/", exist_ok=True)
            np.save(f"data_loader/{DB}/Resnet_Features.npy", np.array(noise_feat))

        os.makedirs(f"data_loader/{DB}/", exist_ok=True)
        np.save(f"data_loader/{DB}/Complete_frames.npy", np.array(complete_frames))


# from TransUNet_tf_main.transunet


def Read_data2(DB):
    if DB == "Face_Forensics":

        base_path = "Dataset/Dataset11/FaceForensics++_C23/original/"

        complete_frames = []

        listed = os.listdir(base_path)

        combined_paths = [os.path.join(base_path, j) for j in listed][:4]

        for vid_path in combined_paths:
            extracted_frames = extract_frames(vid_path)

            complete_frames.extend(extracted_frames)

        try:
            noise_feat = np.load(f"data_loader/{DB}/Resnet_Features.npy")
        except:
            noise_feat = []
            for img in complete_frames:
                F = Features(img)
                Resnet_feat = F.Resnet_101_features()
                noise_feat.append(Resnet_feat)

            os.makedirs(f"data_loader/{DB}/", exist_ok=True)
            np.save(f"data_loader/{DB}/Resnet_Features.npy", np.array(noise_feat))
        print("GAN Training Starts....")
        # gan = GAN(np.array(noise_feat))
        # gan.train(epochs=5000, batch_size=32, sample_interval=10)
        # os.makedirs("models/", exist_ok=True)
        #
        # # Save the individual pieces
        # gan.generator.save(f"models/{DB}/gan_generator.keras")
        # gan.discriminator.save(f"models/{DB}/gan_discriminator.keras")
        #
        # # Save the combined model architecture
        # gan.combined.save(f"models/{DB}/gan_combined.keras")
        #
        # generator = load_model(f"models/{DB}/gan_generator.keras", compile=False)
        # discriminator = load_model(f"models/{DB}/gan_discriminator.keras", compile=False)
        # combined = load_model(f"models/{DB}/gan_combined.keras", compile=False)

        # feat1 = np.load(f"data_loader/{DB}/Resnet_Features.npy")

        # try:
        #     combined_images = np.load(f"data_loader/{DB}/combined_images.npy")
        # except:
        # only_gan = []
        # combined_images = []
        # for index, features in enumerate(feat1):
        #     features = features.reshape(1, -1)
        #     gan_image = generator.predict(features)
        #     gan_image = cv2.resize(gan_image[0], dsize=(224, 224))
        #     gan_image = np.expand_dims(gan_image, axis=-1)
        #     com_img = np.concatenate([complete_frames[index], gan_image], axis=-1)
        #     only_gan.append(gan_image)
        #     combined_images.append(com_img)
        #
        # np.save(f"data_loader/{DB}/Gan_gen_images.npy", np.array(only_gan))
        # np.save(f"data_loader/{DB}/Combined_images.npy", np.array(combined_images))

        combined_images = np.load(f"data_loader/{DB}/Combined_images.npy")[:10]

        x_train, x_test, y_train, y_test = train_test_split(np.array(combined_images), np.array(complete_frames)[:10],
                                                            test_size=0.10,
                                                            random_state=42)

        DTED_based_W_Net(x_train, x_test, y_train, y_test, 1, model=DB)

    if DB == "Celeb_DF":

        base_path = "Dataset/Dataset22/Celeb_real/"

        complete_frames = []

        listed = os.listdir(base_path)

        combined_paths = [os.path.join(base_path, j) for j in listed][:4]

        for vid_path in combined_paths:
            extracted_frames = extract_frames(vid_path)

            complete_frames.extend(extracted_frames)

        try:
            noise_feat = np.load(f"data_loader/{DB}/Resnet_Features.npy")
        except:
            noise_feat = []
            for img in complete_frames:
                F = Features(img)
                Resnet_feat = F.Resnet_101_features()
                noise_feat.append(Resnet_feat)

            os.makedirs(f"data_loader/{DB}/", exist_ok=True)
            np.save(f"data_loader/{DB}/Resnet_Features.npy", np.array(noise_feat))
        print("GAN Training Starts....")
        gan = GAN(np.array(noise_feat))
        gan.train(epochs=1000, batch_size=32, sample_interval=10)
        os.makedirs(f"models/{DB}/", exist_ok=True)

        # Save the individual pieces
        gan.generator.save(f"models/{DB}/gan_generator.keras")
        gan.discriminator.save(f"models/{DB}/gan_discriminator.keras")

        # Save the combined model architecture
        gan.combined.save(f"models/{DB}/gan_combined.keras")

        generator = load_model(f"models/{DB}/gan_generator.keras", compile=False)
        discriminator = load_model(f"models/{DB}/gan_discriminator.keras", compile=False)
        combined = load_model(f"models/{DB}/gan_combined.keras", compile=False)

        feat1 = np.load(f"data_loader/{DB}/Resnet_Features.npy")

        try:
            combined_images = np.load(f"data_loader/{DB}/combined_images.npy")
        except:
            only_gan = []
            combined_images = []
            for index, features in enumerate(feat1):
                features = features.reshape(1, -1)
                gan_image = generator.predict(features)
                gan_image = cv2.resize(gan_image[0], dsize=(224, 224))
                gan_image = np.expand_dims(gan_image, axis=-1)
                com_img = np.concatenate([complete_frames[index], gan_image], axis=-1)
                only_gan.append(gan_image)
                combined_images.append(com_img)

            np.save(f"data_loader/{DB}/Gan_gen_images.npy", np.array(only_gan))
            np.save(f"data_loader/{DB}/Combined_images.npy", np.array(combined_images))

        # combined_images = np.load(f"data_loader/{DB}/Combined_images.npy")[:10]

        x_train, x_test, y_train, y_test = train_test_split(np.array(combined_images), np.array(complete_frames)[:10],
                                                            test_size=0.10,
                                                            random_state=42)

        DTED_based_W_Net(x_train, x_test, y_train, y_test, 1, model=DB)

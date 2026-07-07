import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from Sub_Functions.GAN import GAN
from termcolor import cprint
from Sub_Functions.Load_data import Split_data
import os
from keras.models import load_model
import cv2
from W_NET.W_net import Proposed_model
from Sub_Functions.models import UNetPP
from Sub_Functions.models import Unet1
from Sub_Functions.models import ResUNet
from Sub_Functions.models import ResUNetPP
from Sub_Functions.models import Single_TransUNet
from Sub_Functions.models import Attention_UNet
from Sub_Functions.models import DeepLabV3Plus
from Sub_Functions.Scramble_image import Scramble_Image_bio, Descramble_Image_bio
from Sub_Functions.Features import Features

from TransUNet_tf_main.transunet.decoder_layers import DecoderCup

import TransUNet_tf_main.transunet.decoder_layers as decoder_layers


class Analysis:

    def __init__(self, DB):
        self.DB = DB
        self.epochs = 100

    def getting_data_from_Cloud(self):

        data = np.load(f"data_loader/{self.DB}/Cloud_data.npy")

        cprint("Data Fetched Successfully from Cloud.....", color="green", on_color="on_grey", attrs=["bold"])

        return data

    def Image_Analysis(self):
        global model1, model2, model3, model4, model5, model6, model7, model8
        num_images = [200, 400, 600, 800, 1000]

        for imgs in range(len(num_images)):
            cprint(f"Currently running Image Analysis for {num_images[imgs]} Images...", color="blue",
                   on_color="on_grey", attrs=["bold"])

            frames, resnet_feat = Split_data(DB=self.DB, num=num_images[imgs])

            # gan = GAN(np.array(resnet_feat))
            # gan.train(epochs=5000, batch_size=32, sample_interval=10)
            # os.makedirs("models/", exist_ok=True)
            #
            # gan.generator.save(f"models/{self.DB}/gan_generator{num_images[imgs]}.keras")
            # gan.discriminator.save(f"models/{self.DB}/gan_discriminator{num_images[imgs]}.keras")
            #
            # gan.combined.save(f"models/{self.DB}/gan_combined{num_images[imgs]}.keras")

            generator = load_model(f"models/{self.DB}/gan_generator.keras", compile=False)

            only_gan = []
            combined_images = []
            for index, features in enumerate(resnet_feat):
                features = features.reshape(1, -1)
                gan_image = generator.predict(features)
                gan_image = cv2.resize(gan_image[0], dsize=(224, 224))
                gan_image = np.expand_dims(gan_image, axis=-1)
                com_img = np.concatenate([frames[index], gan_image], axis=-1)
                only_gan.append(gan_image)
                combined_images.append(com_img)

            models = [Unet1, UNetPP, Attention_UNet, ResUNet, ResUNetPP, Single_TransUNet, DeepLabV3Plus,
                      Proposed_model]
            x_train, x_test, y_train, y_test = train_test_split(np.array(combined_images)[:20],
                                                                np.array(frames)[:20],
                                                                test_size=0.10,
                                                                random_state=42)
            for model in models:
                A = model(x_train, y_train, 1, self.DB)
                m = A.Build_model1()
                # DTED_based_W_Net(x_train, x_test, y_train, y_test, 1, model=self.DB)

            try:
                model1 = load_model(f"Saved_models/{self.DB}/UNet.keras")
                model2 = load_model(f"Saved_models/{self.DB}/Attention_UNet.keras")
                model3 = load_model(f"Saved_models/{self.DB}/ResUNet.keras")
                model4 = load_model(f"Saved_models/{self.DB}/ResUNetPP.keras")
                model5 = load_model(f"Saved_models/{self.DB}/DeepLab.keras")
                model6 = load_model(f"Saved_models/{self.DB}/Single_TransUNet.keras",
                                    custom_objects={"DecoderCup": DecoderCup,
                                                    "SegmentationHead": decoder_layers.SegmentationHead}
                                    )
                model7 = load_model(f"Saved_models/{self.DB}/UNetPP.keras")
                model8 = load_model(f"Saved_models/{self.DB}/Wnet_prop.keras",
                                    custom_objects={"DecoderCup": DecoderCup,
                                                    "SegmentationHead": decoder_layers.SegmentationHead}
                                    )
            except:

                pass

            loaded_models = [model1, model2, model3, model4, model5, model6, model7, model8]

            final_results = []
            for m1 in loaded_models:
                out = []
                for index, img1 in enumerate(np.array(combined_images)):
                    img1 = np.expand_dims(img1,axis=0)
                    pred_image = m1.predict(img1)
                    squeezed = np.squeeze(pred_image).astype(frames[index].dtype)
                    final_image = cv2.add(frames[index], squeezed)
                    scrambled_img = Scramble_Image_bio(final_image, index)
                    out.append(scrambled_img)

                np.save(f"data_loader/{self.DB}/Cloud_data.npy", np.array(out))

                cloud_data1 = self.getting_data_from_Cloud()

                complete_rescrambled_image = []
                for index1, re_img in enumerate(cloud_data1):
                    resc_image = Descramble_Image_bio(re_img, index1)
                    complete_rescrambled_image.append(resc_image)

                res_feat_final = []

                for u in complete_rescrambled_image:
                    F = Features(u)
                    res_feat = F.Resnet_101_features()
                    res_feat_final.append(res_feat)

                only_gan = []
                combined_images = []
                for index, features in enumerate(res_feat_final):
                    features = features.reshape(1, -1)
                    gan_image = generator.predict(features)
                    gan_image = cv2.resize(gan_image[0], dsize=(224, 224))
                    gan_image = np.expand_dims(gan_image, axis=-1)
                    com_img = np.concatenate([complete_rescrambled_image[index], gan_image], axis=-1)
                    only_gan.append(gan_image)
                    combined_images.append(com_img)

                models = [Unet1, UNetPP, Attention_UNet, ResUNet, ResUNetPP, Single_TransUNet, DeepLabV3Plus,
                          Proposed_model]
                x_train, x_test, y_train, y_test = train_test_split(np.array(combined_images),
                                                                    np.array(complete_rescrambled_image)[:10],
                                                                    test_size=0.10,
                                                                    random_state=42)
                # for model in models:
                #     A = model(x_train, x_test, self.epochs, self.DB)
                #     m = A.Build_model1()

                # for index1, re_img in enumerate(cloud_data1):

    def Noise_Analysis(self):

        noises = ['Gaussian_noise', "salt_pepper_noise"]

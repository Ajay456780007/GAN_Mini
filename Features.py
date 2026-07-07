import numpy as np
import pandas as pd
from keras.applications import ResNet101
import cv2
from keras.models import load_model, Model
from keras.utils import plot_model
from keras.layers import Dense
from keras.layers import Input, Dense, Dropout, BatchNormalization, Flatten, Activation, GlobalAveragePooling2D, Conv2D, \
    MaxPooling2D


# https://www.kaggle.com/code/darthmanav/resnet-50-feature-extraction

model = ResNet101(weights="imagenet", include_top=True)
# model = Model(model.input, model.layers[-1].output)
x = model.layers[-2].output
x = Dropout(0.5)(x)
x = Flatten()(x)
x = BatchNormalization()(x)
x = Dense(1024, kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.5)(x)
x = Dense(512, kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.5)(x)
x = Dense(128, kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
out = Dropout(0.5)(x)

model = Model(model.input, out)


class Features:

    def __init__(self, image):
        self.image = image

    def Resnet_101_features(self):
        img = cv2.resize(self.image, dsize=(224, 224))
        img = np.expand_dims(img, axis=0)

        pred = model.predict(img)
        pred = np.squeeze(pred)
        return pred

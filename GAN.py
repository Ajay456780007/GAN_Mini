from __future__ import print_function, division

import os

from keras.datasets import mnist
from keras.layers import Input, Dense, Reshape, Flatten, Dropout
from keras.layers import BatchNormalization, Activation, ZeroPadding2D
from keras.layers import LeakyReLU
from keras.layers import UpSampling2D, Conv2D
from keras.models import Sequential, Model
from keras.optimizers import Adam
import tensorflow as tf
import matplotlib.pyplot as plt
from keras.layers import Lambda
import sys

import numpy as np
from keras.src.layers import PReLU, Multiply, Add, Concatenate
from keras.src.utils import plot_model

from Sub_Functions.Load_data import Split_data


class SobelLayer(tf.keras.layers.Layer):

    def call(self, x):

        gx = tf.image.sobel_edges(x)

        dx = gx[...,0]
        dy = gx[...,1]

        edge = tf.sqrt(dx**2 + dy**2)

        edge = tf.reduce_mean(edge, axis=-1, keepdims=True)

        return edge

def DenseBlock(x, filters=64):

    x1 = Conv2D(filters,3,padding='same')(x)
    x1 = PReLU(shared_axes=[1,2])(x1)

    c1 = Concatenate()([x,x1])

    x2 = Conv2D(filters,3,padding='same')(c1)
    x2 = PReLU(shared_axes=[1,2])(x2)

    c2 = Concatenate()([c1,x2])

    x3 = Conv2D(filters,3,padding='same')(c2)
    x3 = PReLU(shared_axes=[1,2])(x3)

    c3 = Concatenate()([c2,x3])

    x4 = Conv2D(filters,3,padding='same')(c3)
    x4 = PReLU(shared_axes=[1,2])(x4)

    c4 = Concatenate()([c3,x4])

    out = Conv2D(filters,3,padding='same')(c4)

    return out

def RRDB(x, filters=64):

    y = DenseBlock(x,filters)

    scaled1 = Lambda(lambda t: t * 0.2)(y)
    y = Add()([x, scaled1])

    y = DenseBlock(y, filters)

    scaled2 = Lambda(lambda t: t * 0.2)(y)
    y = Add()([x, scaled2])

    y = DenseBlock(y, filters)

    scaled3 = Lambda(lambda t: t * 0.2)(y)
    out = Add()([x, scaled3])

    return out


class GAN():
    def __init__(self, noise_vector):
        self.img_rows = 28
        self.img_cols = 28
        self.channels = 1
        self.img_shape = (self.img_rows, self.img_cols, self.channels)
        self.latent_dim = 128
        self.noise = noise_vector

        # Build and compile the discriminator with its own optimizer instance
        optimizer_d = Adam(0.0002, 0.5)
        self.discriminator = self.build_discriminator()
        self.discriminator.compile(loss='binary_crossentropy',
                                   optimizer=optimizer_d,
                                   metrics=['accuracy'])

        os.makedirs("Architecture", exist_ok=True)
        plot_model(
            self.discriminator,
            to_file="Architecture/Discriminator.png",
            show_shapes=True,
            show_layer_names=True,
            expand_nested=True,
            dpi=200
        )


        # Build the generator
        print("Building generator...")
        self.generator = self.build_generator()
        print("Generator built.")

        print("Saving generator architecture...")
        plot_model(
            self.generator,
            to_file="Architecture/Generator.png",
            show_shapes=True,
            show_layer_names=True,
            expand_nested=True
        )
        print("Generator saved.")
        # The generator takes noise as input and generates imgs
        z = Input(shape=(self.latent_dim,))
        img = self.generator(z)

        # For the combined model we will only train the generator
        self.discriminator.trainable = False

        # The discriminator takes generated images as input and determines validity
        validity = self.discriminator(img)

        # The combined model (stacked generator and discriminator)
        # Trains the generator to fool the discriminator with its own optimizer instance
        optimizer_c = Adam(0.0002, 0.5)
        self.combined = Model(z, validity)
        plot_model(
            self.combined,
            to_file="Architecture/GAN.png",
            show_shapes=True,
            show_layer_names=True,
            expand_nested=True,
            dpi=200
        )

        self.combined.compile(loss='binary_crossentropy', optimizer=optimizer_c)

    def build_generator(self):

        latent_dim = self.latent_dim
        img_shape = self.img_shape
        noise = Input(shape=(latent_dim,))

        x = Dense(256)(noise)
        x = LeakyReLU(0.2)(x)
        x = BatchNormalization()(x)

        x = Dense(512)(x)
        x = LeakyReLU(0.2)(x)
        x = BatchNormalization()(x)

        x = Dense(1024)(x)
        x = LeakyReLU(0.2)(x)
        x = BatchNormalization()(x)

        x = Dense(np.prod(img_shape), activation='tanh')(x)

        img = Reshape(img_shape)(x)
        img_rgb = Concatenate()([img, img, img])
        edge = SobelLayer()(img_rgb)

        e = Conv2D(64, 3, padding='same')(edge)
        e = PReLU(shared_axes=[1, 2])(e)

        e = Conv2D(64, 3, padding='same')(e)
        e = PReLU(shared_axes=[1, 2])(e)

        e = Conv2D(64, 3, padding='same')(e)
        e = PReLU(shared_axes=[1, 2])(e)

        e = RRDB(e, 64)
        e = RRDB(e, 64)
        e = RRDB(e, 64)

        attention = Conv2D(64, 3, padding='same')(e)
        attention = Activation('sigmoid')(attention)

        feat = Conv2D(64, 3, padding='same')(img_rgb)
        feat = PReLU(shared_axes=[1, 2])(feat)

        enhanced = Multiply()([feat, attention])

        enhanced = Conv2D(64, 3, padding='same')(enhanced)
        enhanced = PReLU(shared_axes=[1, 2])(enhanced)

        enhanced = UpSampling2D(size=(1, 1))(enhanced)

        enhanced = Conv2D(
            3,
            3,
            activation='tanh',
            padding='same'
        )(enhanced)

        enhanced = Lambda(
            lambda t: tf.image.rgb_to_grayscale(t)
        )(enhanced)

        output = Add()([img, enhanced])

        return Model(noise, output)

    def build_discriminator(self):

        model = Sequential()

        model.add(Flatten(input_shape=self.img_shape))
        model.add(Dense(512))
        model.add(LeakyReLU(alpha=0.2))
        model.add(Dense(256))
        model.add(LeakyReLU(alpha=0.2))
        model.add(Dense(1, activation='sigmoid'))
        model.summary()

        img = Input(shape=self.img_shape)
        validity = model(img)

        return Model(img, validity)

    def train(self, epochs, batch_size=128, sample_interval=50):

        # Load the dataset
        (X_train, _), (_, _) = mnist.load_data()

        X_train = X_train / 127.5 - 1.
        X_train = np.expand_dims(X_train, axis=3)

        valid = np.ones((batch_size, 1))
        fake = np.zeros((batch_size, 1))

        for epoch in range(epochs):

            idx_mnist = np.random.randint(0, X_train.shape[0], batch_size)
            imgs = X_train[idx_mnist]

            # 2. Grab a random batch of ResNet features matching the same batch_size
            idx_noise = np.random.randint(0, self.noise.shape[0], batch_size)
            noise_batch = self.noise[idx_noise]
            # Generate a batch of new images
            gen_imgs = self.generator.predict(noise_batch)

            # Train the discriminator
            d_loss_real = self.discriminator.train_on_batch(imgs, valid)
            d_loss_fake = self.discriminator.train_on_batch(gen_imgs, fake)
            d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

            # ---------------------
            #  Train Generator
            # ---------------------

            # noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            # noise = self.noise
            # Train the generator (to have the discriminator label samples as valid)
            g_loss = self.combined.train_on_batch(noise_batch, valid)

            # Plot the progress
            print("%d [D loss: %f, acc.: %.2f%%] [G loss: %f]" % (epoch, d_loss[0], 100 * d_loss[1], g_loss))

            # If at save interval => save generated image samples
            if epoch % sample_interval == 0:
                self.sample_images(epoch)

    def sample_images(self, epoch):
        r, c = 5, 5
        noise = np.random.normal(0, 1, (r * c, self.latent_dim))
        gen_imgs = self.generator.predict(noise)

        # Rescale images 0 - 1
        gen_imgs = 0.5 * gen_imgs + 0.5

        fig, axs = plt.subplots(r, c)
        cnt = 0
        for i in range(r):
            for j in range(c):
                axs[i, j].imshow(gen_imgs[cnt, :, :, 0], cmap='gray')
                axs[i, j].axis('off')
                cnt += 1
        os.makedirs("images/", exist_ok=True)
        fig.savefig("images/%d.png" % epoch)
        plt.close()

# if __name__ == '__main__':

frames, resnet_feat = Split_data(DB="Celeb_DF", num=10)

gan = GAN(np.array(resnet_feat))
gan.train(epochs=5000, batch_size=32, sample_interval=10)

# https://www.tensorflow.org/api_docs/python/tf/image/sobel_edges

# https://arxiv.org/pdf/2003.09085
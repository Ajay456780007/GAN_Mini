import os
import tensorflow as tf

tfk = tf.keras
tfkl = tf.keras.layers


class Unet1:

    def __init__(self, x_train, y_train, epochs, DB):

        self.x_train = x_train
        self.y_train = y_train
        self.DB = DB
        self.epochs = epochs

    def conv_block(self, x, filters):
        x = tfkl.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tfkl.Conv2D(filters, 3, padding="same", activation="relu")(x)
        return x

    def encoder_block(self, x, filters):
        f = self.conv_block(x, filters)
        p = tfkl.MaxPooling2D((2, 2))(f)
        return f, p

    def decoder_block(self, x, skip, filters):
        x = tfkl.UpSampling2D((2, 2))(x)
        x = tfkl.Concatenate()([x, skip])
        x = self.conv_block(x, filters)
        return x

    def Build_model1(self, image_size=224,
                     num_classes=3,
                     final_act='softmax'):
        inputs = tfkl.Input(shape=(image_size, image_size, 4))

        s1, p1 = self.encoder_block(inputs, 64)
        s2, p2 = self.encoder_block(p1, 128)
        s3, p3 = self.encoder_block(p2, 256)
        s4, p4 = self.encoder_block(p3, 512)

        b = self.conv_block(p4, 1024)

        d1 = self.decoder_block(b, s4, 512)
        d2 = self.decoder_block(d1, s3, 256)
        d3 = self.decoder_block(d2, s2, 128)
        d4 = self.decoder_block(d3, s1, 64)

        outputs = tfkl.Conv2D(num_classes,
                              kernel_size=1,
                              activation=final_act)(d4)

        model = tfk.Model(inputs, outputs, name="UNet")

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        model.fit(
            self.x_train,
            self.y_train,
            batch_size=4,
            epochs=self.epochs,
            validation_split=0.2
        )

        os.makedirs(f"Saved_models/{self.DB}/", exist_ok=True)

        try:
            model.save(f"Saved_models/{self.DB}/UNet.keras")
        except:
            pass


        return model


class Attention_UNet:

    def __init__(self, x_train, y_train, epochs, DB):

        self.x_train = x_train
        self.y_train = y_train
        self.DB = DB
        self.epochs = epochs

    def conv_block(self, x, filters):
        x = tfkl.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tfkl.Conv2D(filters, 3, padding="same", activation="relu")(x)
        return x

    def encoder_block(self, x, filters):
        f = self.conv_block(x, filters)
        p = tfkl.MaxPooling2D((2, 2))(f)
        return f, p

    def attention_gate(self, skip, gating, filters):
        theta_x = tfkl.Conv2D(filters, 1, padding="same")(skip)
        phi_g = tfkl.Conv2D(filters, 1, padding="same")(gating)

        add = tfkl.Add()([theta_x, phi_g])
        add = tfkl.Activation("relu")(add)

        psi = tfkl.Conv2D(1, 1, padding="same")(add)
        psi = tfkl.Activation("sigmoid")(psi)

        out = tfkl.Multiply()([skip, psi])

        return out


    def decoder_block(self, x, skip, filters):
        x = tfkl.UpSampling2D((2, 2))(x)

        skip = self.attention_gate(skip, x, filters)

        x = tfkl.Concatenate()([x, skip])

        x = self.conv_block(x, filters)

        return x

    def Build_model1(self,
                     image_size=224,
                     num_classes=3,
                     final_act='softmax'):
        inputs = tfkl.Input(shape=(image_size, image_size, 4))

        s1, p1 = self.encoder_block(inputs, 64)
        s2, p2 = self.encoder_block(p1, 128)
        s3, p3 = self.encoder_block(p2, 256)
        s4, p4 = self.encoder_block(p3, 512)

        b = self.conv_block(p4, 1024)

        d1 = self.decoder_block(b, s4, 512)
        d2 = self.decoder_block(d1, s3, 256)
        d3 = self.decoder_block(d2, s2, 128)
        d4 = self.decoder_block(d3, s1, 64)

        outputs = tfkl.Conv2D(
            num_classes,
            kernel_size=1,
            activation=final_act
        )(d4)

        model = tfk.Model(
            inputs,
            outputs,
            name="Attention_UNet"
        )

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        model.fit(
            self.x_train,
            self.y_train,
            batch_size=4,
            epochs=self.epochs,
            validation_split=0.2
        )

        os.makedirs(f"Saved_models/{self.DB}/", exist_ok=True)

        try:
            model.save(f"Saved_models/{self.DB}/Attention_UNet.keras")
        except:
            pass

        return model


class ResUNet:

    def __init__(self, x_train, y_train, epochs, DB):

        self.x_train = x_train
        self.y_train = y_train
        self.DB = DB
        self.epochs = epochs


    def residual_block(self, x, filters):
        shortcut = x

        # Match dimensions if needed
        if shortcut.shape[-1] != filters:
            shortcut = tfkl.Conv2D(filters, 1, padding="same")(shortcut)

        x = tfkl.Conv2D(filters, 3, padding="same")(x)
        x = tfkl.BatchNormalization()(x)
        x = tfkl.Activation("relu")(x)

        x = tfkl.Conv2D(filters, 3, padding="same")(x)
        x = tfkl.BatchNormalization()(x)

        x = tfkl.Add()([x, shortcut])
        x = tfkl.Activation("relu")(x)

        return x

    def encoder_block(self, x, filters):
        f = self.residual_block(x, filters)
        p = tfkl.MaxPooling2D((2, 2))(f)

        return f, p

    def decoder_block(self, x, skip, filters):
        x = tfkl.UpSampling2D((2, 2))(x)

        x = tfkl.Concatenate()([x, skip])

        x = self.residual_block(x, filters)

        return x

    def Build_model1(self,
                     image_size=224,
                     num_classes=3,
                     final_act='softmax'):
        inputs = tfkl.Input(shape=(image_size, image_size, 4))

        s1, p1 = self.encoder_block(inputs, 64)

        s2, p2 = self.encoder_block(p1, 128)

        s3, p3 = self.encoder_block(p2, 256)

        s4, p4 = self.encoder_block(p3, 512)

        b = self.residual_block(p4, 1024)

        d1 = self.decoder_block(b, s4, 512)

        d2 = self.decoder_block(d1, s3, 256)

        d3 = self.decoder_block(d2, s2, 128)

        d4 = self.decoder_block(d3, s1, 64)

        outputs = tfkl.Conv2D(num_classes, kernel_size=1, activation=final_act)(d4)

        model = tfk.Model(inputs, outputs, name="ResUNet")

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        model.fit(
            self.x_train,
            self.y_train,
            batch_size=4,
            epochs=self.epochs,
            validation_split=0.2
        )

        os.makedirs(f"Saved_models/{self.DB}/", exist_ok=True)

        try:
            model.save(f"Saved_models/{self.DB}/ResUNet.keras")
        except:
            pass

        return model


import tensorflow as tf

tfk = tf.keras
tfkl = tf.keras.layers


class ResUNetPP:

    def __init__(self, x_train, y_train, epochs, DB):

        self.x_train = x_train
        self.y_train = y_train
        self.DB = DB
        self.epochs = epochs


    def residual_block(self, x, filters):
        shortcut = x

        if shortcut.shape[-1] != filters:
            shortcut = tfkl.Conv2D(filters, 1, padding="same")(shortcut)

        x = tfkl.Conv2D(filters, 3, padding="same")(x)
        x = tfkl.BatchNormalization()(x)
        x = tfkl.Activation("relu")(x)

        x = tfkl.Conv2D(filters, 3, padding="same")(x)
        x = tfkl.BatchNormalization()(x)

        x = tfkl.Add()([x, shortcut])
        x = tfkl.Activation("relu")(x)

        return x

    def se_block(self, x):
        filters = x.shape[-1]

        se = tfkl.GlobalAveragePooling2D()(x)
        se = tfkl.Dense(filters // 8, activation="relu")(se)
        se = tfkl.Dense(filters, activation="sigmoid")(se)
        se = tfkl.Reshape((1, 1, filters))(se)

        return tfkl.Multiply()([x, se])

    def attention_gate(self, skip, gating, filters):
        theta = tfkl.Conv2D(filters, 1, padding="same")(skip)
        phi = tfkl.Conv2D(filters, 1, padding="same")(gating)

        x = tfkl.Add()([theta, phi])
        x = tfkl.Activation("relu")(x)

        x = tfkl.Conv2D(1, 1, padding="same", activation="sigmoid")(x)

        return tfkl.Multiply()([skip, x])

    def aspp(self, x, filters):
        b1 = tfkl.Conv2D(filters, 1, padding="same", dilation_rate=1, activation="relu")(x)

        b2 = tfkl.Conv2D(filters, 3, padding="same", dilation_rate=6, activation="relu")(x)

        b3 = tfkl.Conv2D(filters, 3, padding="same", dilation_rate=12, activation="relu")(x)

        b4 = tfkl.Conv2D(filters, 3, padding="same", dilation_rate=18, activation="relu")(x)

        x = tfkl.Concatenate()([b1, b2, b3, b4])

        x = tfkl.Conv2D(filters, 1, padding="same", activation="relu")(x)

        return x

    def encoder_block(self, x, filters):
        x = self.residual_block(x, filters)

        x = self.se_block(x)

        p = tfkl.MaxPooling2D((2, 2))(x)

        return x, p

    def decoder_block(self, x, skip, filters):
        x = tfkl.UpSampling2D((2, 2))(x)

        skip = self.attention_gate(skip, x, filters)

        x = tfkl.Concatenate()([x, skip])

        x = self.residual_block(x, filters)

        x = self.se_block(x)

        return x

    def Build_model1(self, image_size=224, num_classes=3, final_act="softmax"):
        inputs = tfkl.Input(shape=(image_size, image_size, 4))

        s1, p1 = self.encoder_block(inputs, 64)

        s2, p2 = self.encoder_block(p1, 128)

        s3, p3 = self.encoder_block(p2, 256)

        s4, p4 = self.encoder_block(p3, 512)

        b = self.aspp(p4, 1024)

        d1 = self.decoder_block(b, s4, 512)

        d2 = self.decoder_block(d1, s3, 256)

        d3 = self.decoder_block(d2, s2, 128)

        d4 = self.decoder_block(d3, s1, 64)

        outputs = tfkl.Conv2D(num_classes, 1, activation=final_act)(d4)

        model = tfk.Model(inputs, outputs, name="ResUNetPP")

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        model.fit(
            self.x_train,
            self.y_train,
            batch_size=4,
            epochs=self.epochs,
            validation_split=0.2
        )

        os.makedirs(f"Saved_models/{self.DB}/", exist_ok=True)

        try:
            model.save(f"Saved_models/{self.DB}/ResUNetPP.keras")
        except:
            pass

        return model


class UNetPP:

    def __init__(self, x_train, y_train, epochs, DB):

        self.x_train = x_train
        self.y_train = y_train
        self.DB = DB
        self.epochs = epochs

    def conv_block(self, x, filters):
        x = tfkl.Conv2D(filters, 3, padding="same")(x)
        x = tfkl.BatchNormalization()(x)
        x = tfkl.Activation("relu")(x)

        x = tfkl.Conv2D(filters, 3, padding="same")(x)
        x = tfkl.BatchNormalization()(x)
        x = tfkl.Activation("relu")(x)

        return x

    def Build_model1(self,
                     image_size=224,
                     num_classes=3,
                     final_act="softmax"):
        inputs = tfkl.Input(shape=(image_size, image_size, 4))

        pool = tfkl.MaxPooling2D((2, 2))
        up = tfkl.UpSampling2D((2, 2))

        # ---------------- Encoder ---------------- #

        x00 = self.conv_block(inputs, 64)

        x10 = self.conv_block(pool(x00), 128)

        x20 = self.conv_block(pool(x10), 256)

        x30 = self.conv_block(pool(x20), 512)

        x40 = self.conv_block(pool(x30), 1024)

        # ---------------- Nested Decoder ---------------- #

        x01 = self.conv_block(tfkl.Concatenate()([x00, up(x10)]), 64)

        x11 = self.conv_block(tfkl.Concatenate()([x10, up(x20)]), 128)

        x21 = self.conv_block(tfkl.Concatenate()([x20, up(x30)]), 256)

        x31 = self.conv_block(tfkl.Concatenate()([x30, up(x40)]), 512)

        x02 = self.conv_block(tfkl.Concatenate()([x00, x01, up(x11)]), 64)

        x12 = self.conv_block(tfkl.Concatenate()([x10, x11, up(x21)]), 128)

        x22 = self.conv_block(tfkl.Concatenate()([x20, x21, up(x31)]), 256)

        x03 = self.conv_block(tfkl.Concatenate()([x00, x01, x02, up(x12)]), 64)

        x13 = self.conv_block(tfkl.Concatenate()([x10, x11, x12, up(x22)]), 128)

        x04 = self.conv_block(tfkl.Concatenate()([x00, x01, x02, x03, up(x13)]), 64)

        outputs = tfkl.Conv2D(num_classes, kernel_size=1, activation=final_act)(x04)

        model = tfk.Model(inputs, outputs, name="UNetPP")

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        model.fit(
            self.x_train,
            self.y_train,
            batch_size=4,
            epochs=self.epochs,
            validation_split=0.2
        )

        os.makedirs(f"Saved_models/{self.DB}/", exist_ok=True)

        try:
            model.save(f"Saved_models/{self.DB}/UNetPP.keras")
        except:
            pass

        return model


class DeepLabV3Plus:

    def __init__(self, x_train, y_train, epochs, DB):

        self.x_train = x_train
        self.y_train = y_train
        self.DB = DB
        self.epochs = epochs


    def conv_block(self, x, filters, kernel_size=3, dilation_rate=1):
        x = tfkl.Conv2D(filters, kernel_size, padding="same", dilation_rate=dilation_rate, use_bias=False)(x)

        x = tfkl.BatchNormalization()(x)
        x = tfkl.Activation("relu")(x)

        return x

    def ASPP(self, x, filters):
        b1 = self.conv_block(x, filters, kernel_size=1, dilation_rate=1)

        b2 = self.conv_block(x, filters, dilation_rate=6)

        b3 = self.conv_block(x, filters, dilation_rate=12)

        b4 = self.conv_block(x, filters, dilation_rate=18)

        b5 = tfkl.GlobalAveragePooling2D()(x)
        b5 = tfkl.Dense(filters, activation="relu")(b5)
        b5 = tfkl.Reshape((1, 1, filters))(b5)
        b5 = tfkl.UpSampling2D(size=(x.shape[1], x.shape[2]), interpolation="bilinear")(b5)

        x = tfkl.Concatenate()([b1, b2, b3, b4, b5])

        x = self.conv_block(x, filters, kernel_size=1)

        return x

    def Build_model1(self,
                     image_size=224,
                     num_classes=3,
                     final_act="softmax"):
        inputs = tfkl.Input(shape=(image_size, image_size, 4))

        # ---------------- Encoder ---------------- #

        x1 = self.conv_block(inputs, 64)

        x2 = tfkl.MaxPooling2D()(x1)
        x2 = self.conv_block(x2, 128)

        x3 = tfkl.MaxPooling2D()(x2)
        x3 = self.conv_block(x3, 256)

        x4 = tfkl.MaxPooling2D()(x3)
        x4 = self.conv_block(x4, 512)

        # ---------------- ASPP ---------------- #

        x = self.ASPP(x4, 256)

        # ---------------- Decoder ---------------- #

        x = tfkl.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)

        low = self.conv_block(x3, 64, kernel_size=1)

        x = tfkl.Concatenate()([x, low])

        x = self.conv_block(x, 256)

        x = tfkl.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)

        x = self.conv_block(x, 128)

        x = tfkl.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)

        x = self.conv_block(x, 64)

        outputs = tfkl.Conv2D(num_classes, kernel_size=1, activation=final_act)(x)

        model = tfk.Model(inputs, outputs, name="DeepLabV3Plus")

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        model.fit(
            self.x_train,
            self.y_train,
            batch_size=4,
            epochs=self.epochs,
            validation_split=0.2
        )

        os.makedirs(f"Saved_models/{self.DB}/", exist_ok=True)

        try:
            model.save(f"Saved_models/{self.DB}/DeepLab.keras")
        except:
            pass

        return model


import tensorflow as tf
import TransUNet_tf_main.transunet.decoder_layers as decoder_layers
from TransUNet_tf_main.transunet.resnet_v2 import resnet_embeddings

tfk = tf.keras
tfkl = tf.keras.layers


class Single_TransUNet:

    def __init__(self, x_train, y_train, epochs, DB):

        self.x_train = x_train
        self.y_train = y_train
        self.DB = DB
        self.epochs = epochs

    def Build_model1(self,
                     image_size=224,
                     patch_size=16,
                     hybrid=True,
                     grid=(14, 14),
                     hidden_size=768,
                     decoder_channels=[256, 128, 64, 16],
                     n_skip=3,
                     num_classes=3,
                     final_act="softmax",
                     pretrain=True):

        assert image_size % patch_size == 0

        inputs = tfkl.Input(shape=(image_size, image_size, 4))

        if hybrid:

            grid_size = grid

            patch = image_size // 16 // grid_size[0]

            if patch == 0:
                patch = 1

            x, features = resnet_embeddings(
                inputs,
                image_size=image_size,
                n_skip=n_skip,
                pretrain=pretrain,
                get1=1
            )

        else:

            patch = patch_size

            x = inputs

            features = None

        x = tfkl.Conv2D(hidden_size, kernel_size=patch, strides=patch, padding="valid", name="embedding")(x)

        x = decoder_layers.DecoderCup(
            decoder_channels=decoder_channels,
            n_skip=n_skip
        )(x, features)

        outputs = decoder_layers.SegmentationHead(num_classes=num_classes, final_act=final_act,
                                                  name="segmentation_head")(x)

        model = tfk.Model(inputs, outputs, name="Single_TransUNet")

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        model.fit(
            self.x_train,
            self.y_train,
            batch_size=4,
            epochs=self.epochs,
            validation_split=0.2
        )

        os.makedirs(f"Saved_models/{self.DB}/", exist_ok=True)

        try:
            model.save(f"Saved_models/{self.DB}/Single_TransUNet.keras")
        except:
            pass
        return model

# def UNet(x_train,
#          x_test,
#          y_train,
#          y_test,
#          epochs,
#          model):
#     model1 = Build_model1()
#
#     model1.compile(
#         optimizer='adam',
#         loss='mse',
#         metrics=['mae']
#     )
#
#     model1.fit(
#         x_train,
#         y_train,
#         batch_size=4,
#         epochs=epochs,
#         validation_split=0.2
#     )
#
#     os.makedirs(f"Saved_models/{model}/", exist_ok=True)
#
#     try:
#         model1.save(f"Saved_models/{model}/unet.keras")
#     except:
#         pass

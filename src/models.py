from tensorflow.keras.models import Model
from tensorflow.keras.constraints import Constraint
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Conv2D,
    Conv2DTranspose,
    Dense,
    Dropout,
    Flatten,
    Input,
    LeakyReLU,
    MaxPooling2D,
    multiply,
    Reshape,
    UpSampling2D,
    concatenate,
)
import tensorflow as tf

from constants import (
    ADDITIONAL_FILTERS_PER_BLOCK_DISCRIMINATOR,
    BASE_N_FILTERS_DISCRIMINATOR,
    BASE_N_FILTERS_GENERATOR,
    DROPOUT_RATE,
    N_BLOCKS_DISCRIMINATOR,
    N_BLOCKS_GENERATOR,
    N_LABEL_CLASSES,
    NOISE_SHAPE,
    PATCH_SHAPE,
)


class ClipConstraint(Constraint):

	def __init__(self, clip_value):
		self.clip_value = clip_value
 
	def __call__(self, weights):
		return tf.keras.backend.clip(weights, -self.clip_value, self.clip_value)
 
	def get_config(self):
		return {'clip_value': self.clip_value}


def add_discriminator_block(input_layer, block_index, constraint, downsample=True):

    n_filters = (
        BASE_N_FILTERS_DISCRIMINATOR
        + ADDITIONAL_FILTERS_PER_BLOCK_DISCRIMINATOR * block_index
    )

    # TODO Put discriminator kernal size in constants
    conv = Conv2D(n_filters, kernel_size=4, padding="same", activation=LeakyReLU(), kernel_constraint=constraint)(
        input_layer
    )

    if not downsample:
        return conv

    # Note: strided conv (instead of maxpool) to downsample
    return Conv2D(n_filters, kernel_size=2, strides=2, kernel_constraint=constraint)(conv)


def add_generator_block(activations, labels):

    n_filters = BASE_N_FILTERS_GENERATOR

    concatenated = concatenate([activations, labels])

    conv3_first = Conv2D(n_filters, kernel_size=3, padding="same", activation=LeakyReLU())(
        concatenated
    )

    conv3_second = Conv2D(n_filters, kernel_size=3, padding="same", activation="linear")(
        conv3_first
    )

    add = Add()([conv3_second, activations])

    return LeakyReLU()(add)


def get_discriminator_model():

    # Note: the discriminator is not fully conv (needs a specific input shape)
    # The discriminator sees NAIP pixel values with CDL labels concatenated as an extra band
    input_shape_pixels = (PATCH_SHAPE[0], PATCH_SHAPE[1], PATCH_SHAPE[2])
    input_shape_labels = (PATCH_SHAPE[0], PATCH_SHAPE[1], N_LABEL_CLASSES)

    # TODO How do these names get used?  Can I pass in a dict of inputs to the model?
    input_layer_pixels = Input(shape=input_shape_pixels, name="pixels")
    input_layer_labels = Input(shape=input_shape_labels, name="labels")

    constraint = ClipConstraint(0.05)

    current_last_layer_pixels = input_layer_pixels
    for index in range(2):

        current_last_layer_pixels = add_discriminator_block(
            current_last_layer_pixels, index, constraint, downsample=False
        )

    current_last_layer_labels = input_layer_labels
    for index in range(2):

        current_last_layer_labels = add_discriminator_block(
            current_last_layer_labels, index, constraint, downsample=False
        )

    current_last_layer = multiply([current_last_layer_pixels, current_last_layer_labels])
    for index in range(5):
        current_last_layer = add_discriminator_block(current_last_layer, index, constraint, downsample=True)

    flat = Flatten()(current_last_layer)

    dense1 = Dense(512, activation=LeakyReLU(), kernel_constraint=constraint)(flat)
    dropout = Dropout(rate=DROPOUT_RATE)(dense1)
    dense2 = Dense(512, activation=LeakyReLU(), kernel_constraint=constraint)(dropout)

    linear_output = Dense(1, activation="linear", kernel_constraint=constraint)(dense2)

    model = Model(inputs=[input_layer_pixels, input_layer_labels], outputs=[linear_output])
    print(model.summary())
    return model


def get_generator_model():

    # Note: during training, input has the same width and height
    # as the NAIP image patches, but may have a different number of bands
    # TODO Replace NOISE_SHAPE[:2] with Nones to make generator fully conv

    input_shape_noise = (NOISE_SHAPE[0], NOISE_SHAPE[1], NOISE_SHAPE[2])
    input_shape_labels = (PATCH_SHAPE[0], PATCH_SHAPE[1], N_LABEL_CLASSES)

    # TODO How do these names get used?  Can I pass in a dict of inputs to the model?
    input_layer_noise = Input(shape=input_shape_noise, name="noise")
    input_layer_labels = Input(shape=input_shape_labels, name="labels")

    current_last_activation = Conv2D(BASE_N_FILTERS_GENERATOR, kernel_size=3, padding="same", activation=LeakyReLU())(
        input_layer_noise
    )

    for index in range(N_BLOCKS_GENERATOR):
        current_last_activation = add_generator_block(current_last_activation, input_layer_labels)

    dilated_conv = Conv2D(256, kernel_size=3, dilation_rate=2, padding="same", activation=LeakyReLU())(
        current_last_activation
    )

    final_conv = Conv2D(256, kernel_size=3, padding="same", activation=LeakyReLU())(
        dilated_conv
    )

    # Note: NAIP pixel values are in [0, 255],
    # but we map them to [-1, 1] and then use a tanh activation
    # Note: the generator outputs only NAIP pixel values, not CDL classes
    # (they are inputs to the generator, not outputs)
    n_bands = PATCH_SHAPE[2]
    pixel_values = Conv2D(n_bands, kernel_size=3, padding="same", activation="tanh")(
        final_conv
    )

    model = Model(inputs=[input_layer_noise, input_layer_labels], outputs=[pixel_values])
    print(model.summary())

    return model

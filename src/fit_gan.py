import glob
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import tensorflow as tf
import time

from constants import (
    BATCH_SIZE,
    LEARNING_RATE_DISCRIMINATOR,
    LEARNING_RATE_GENERATOR,
    NOISE_SHAPE,
    DISCRIMINATOR_INPUT_NOISE_STD_DEV,
    STEPS_PER_EPOCH,
    LABEL_CONFIG,
    N_LABEL_CLASSES,
    PATCH_SHAPE,
)
from generator import get_naip_patch_generator, inverse_transform, transform
from models import get_discriminator_model, get_generator_model


def discriminator_loss(real_output, fake_output):

    # "Real" refers to the discriminator's output on real images
    # "Fake" refers to the discriminator's output on the generator's images
    return -tf.reduce_mean(real_output) + tf.reduce_mean(fake_output)


def generator_loss(fake_output):

    # "Fake" refers to the discriminator's output on the generator's images
    return -tf.reduce_mean(fake_output)


@tf.function
def train_step(
    image_batch, discriminator, generator, discriminator_optimizer, generator_optimizer
):

    naip_pixels = image_batch[0]
    labels = image_batch[1]

    batch_size = naip_pixels.shape[0]
    noise_shape = (batch_size,) + NOISE_SHAPE    

    # TODO Constant?
    n_discriminator_steps = 5
    for _ in range(n_discriminator_steps):

        input_noise = tf.random.normal(noise_shape, dtype=tf.dtypes.float32)
        discriminator_input_noise = tf.random.normal(
            naip_pixels.shape, stddev=DISCRIMINATOR_INPUT_NOISE_STD_DEV, dtype=tf.dtypes.float32,
        )

        with tf.GradientTape() as disc_tape:
            generated_pixels = generator([input_noise, labels], training=False)
            real_output = discriminator(
                [naip_pixels + discriminator_input_noise, labels], training=True
            )
            fake_output = discriminator(
                [generated_pixels + discriminator_input_noise, labels], training=True
            )
            disc_loss = discriminator_loss(real_output, fake_output)

        gradients_of_discriminator = disc_tape.gradient(
            disc_loss, discriminator.trainable_variables
        )
        discriminator_optimizer.apply_gradients(
            zip(gradients_of_discriminator, discriminator.trainable_variables)
        )

    # TODO Put this in a smaller function, training step for generator?
    with tf.GradientTape() as gen_tape:

        generated_pixels = generator([input_noise, labels], training=True)
        fake_output = discriminator(
            [generated_pixels + discriminator_input_noise, labels], training=False
        )
        gen_loss = generator_loss(fake_output)

    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    generator_optimizer.apply_gradients(
        zip(gradients_of_generator, generator.trainable_variables)
    )

    return gen_loss, disc_loss


def save_real_images(step, batch):

    # TODO Could also save labels?
    pixels = batch[0]

    for image_index in range(pixels.shape[0]):
        filename = f"./naip_patches/naip_patch_step_{step}_{image_index}.png"

        real_image_rgb = inverse_transform(pixels[image_index, :, :, :3]).astype(
            int
        )
        plt.imsave(filename, real_image_rgb)


def save_generator_output(fixed_noise, fixed_labels, generator, discriminator, epoch):

    fake_images = generator([fixed_noise, fixed_labels])

    prediction = discriminator([fake_images, fixed_labels])

    for image_index in range(fixed_noise.shape[0]):
        fake_image_rgb = inverse_transform(
            fake_images[image_index, :, :, :3].numpy()
        ).astype(int)
        filename = (
            f"./generator_output/generated_image_noise_{image_index}_epoch_{epoch}.png"
        )
        plt.imsave(filename, fake_image_rgb)
        # The discriminator wants to push these predictions toward 0
        print(
            f"discriminator's prediction for {filename}: {prediction.numpy()[image_index]}"
        )


def train(naip_patch_generator, epochs=800):

    discriminator = get_discriminator_model()
    generator = get_generator_model()

    # TODO Learning rates from constants file
    generator_optimizer = tf.keras.optimizers.RMSprop(lr=0.00005)
    discriminator_optimizer = tf.keras.optimizers.RMSprop(lr=0.00005)

    # Generate images using the same noise and labels (fixed input) at the end of each epoch
    noise_shape = (BATCH_SIZE,) + NOISE_SHAPE
    fixed_noise = np.random.normal(size=noise_shape)
    fixed_labels = next(naip_patch_generator)[1]

    gen_losses, disc_losses = [], []

    for epoch in range(epochs):

        gen_losses_current_epoch = []
        disc_losses_current_epoch = []

        start = time.time()
        for step in range(STEPS_PER_EPOCH):

            image_batch = next(naip_patch_generator)

            # During the beginning of the first epoch, save a few real NAIP image patches for inspection
            if epoch == 0 and step < 20:
                save_real_images(step, image_batch)

            # TODO Keep history of some recent iterations of the generator, replay
            gen_loss, disc_loss = train_step(
                image_batch,
                discriminator,
                generator,
                discriminator_optimizer,
                generator_optimizer,
            )

            gen_losses_current_epoch.append(gen_loss.numpy())
            disc_losses_current_epoch.append(disc_loss.numpy())

        gen_losses.append(np.mean(gen_losses_current_epoch))
        disc_losses.append(np.mean(disc_losses_current_epoch))

        print("Time for epoch {} is {} sec".format(epoch, time.time() - start))

        # Generate an image with the generator (same noise and labels every time)
        save_generator_output(fixed_noise, fixed_labels, generator, discriminator, epoch)

        prediction_on_real_images = discriminator(image_batch)

        description = (
            f"discriminator wants to push these up"
        )
        print(
            f"discriminator's prediction on real images ({description}):\n{prediction_on_real_images}"
        )

        generator.save_weights(f"saved_models/generator_epoch_{epoch}")

    
    print(f"generator losses {gen_losses}")
    print(f"discriminator losses {disc_losses}")

    # TODO Also plot norm of gradients?
    save_loss_plot(gen_losses, disc_losses)

    return generator, discriminator


def save_loss_plot(gen_losses, disc_losses):

    epochs = len(gen_losses)
    fig, ax = plt.subplots()

    plt.grid(True, axis="y", alpha=0.25, color="grey")
    plt.plot(range(epochs), gen_losses, "b--", label="generator loss")
    plt.plot(range(epochs), disc_losses, "k-", label="discriminator loss")
    plt.ylim(0, 5.5)
    ax.legend()
    plt.savefig("training_losses.png")


def get_naip_means(naip_scenes):

    # Compute means and std deviations per band (R G B NIR)
    naip_sizes = [naip_scene.size for naip_scene in naip_scenes]
    naip_means = [naip_scene.mean(axis=(0, 1)) for naip_scene in naip_scenes]

    # Note: this produces the same result as
    #  np.hstack((X.flatten() for X, Y in naip_scenes)).mean()
    # but uses less memory
    naip_mean = np.average(naip_means, weights=naip_sizes, axis=0)

    return naip_mean.astype(np.float32)


def read_raster_values(raster_path):

    print(f"Reading {raster_path}")
    with rasterio.open(raster_path) as raster:

        # Note: band order is (x, y, band) after call to np.swapaxes
        X = np.swapaxes(raster.read(), 0, 2)

    return X


def read_labeled_naip_values(naip_path):

    naip_X = read_raster_values(naip_path)

    # Note: we map NAIP pixel values in [0, 255] to [-1, 1]
    # Careful: the NAIP values are originally unsigned integers!
    naip_X = transform(naip_X.astype(np.float32))

    # Convention: for each .tif file in naip/, there is a corresponding
    # annotation (label) raster in cdl_annotations/, building_annotations/, etc,
    # of the exact same width and height (spatial dimensions)

    annotations = {}
    # TODO Rename this dirs to "labels" instead of "annotations"?
    # TODO Get these from label config
    for dirname in ["cdl_annotations/", "road_annotations/", "building_annotations/"]:
        annotation_path = naip_path.replace("naip/", dirname)
        annotation_X = read_raster_values(annotation_path).astype(int)
        annotations[dirname] = annotation_X

    labels_one_hot = []
    for label_name, dirname, label_codes in LABEL_CONFIG:
        labels_one_hot.append(np.isin(annotations[dirname], label_codes).astype(np.int32))

    # Note: the pixels and labels have the same spatial dimension, but a different number of bands
    n_naip_bands = PATCH_SHAPE[2]
    return {"pixels": naip_X[:, :, 0:n_naip_bands], "labels": np.concatenate(labels_one_hot, axis=-1)}


def get_labeled_naip_scenes():

    naip_paths = glob.glob("./naip/*tif")
    return [read_labeled_naip_values(naip_path) for naip_path in naip_paths[0:3]]


def main():

    tf.keras.backend.set_floatx("float32")

    naip_scenes = get_labeled_naip_scenes()

    naip_patch_generator = get_naip_patch_generator(naip_scenes)

    generator, discriminator = train(naip_patch_generator)    

    # TODO Plots of gradient norms over time
    # TODO Plots of losses over time
    # TODO Plots of discriminator accuracies over time


if __name__ == "__main__":
    main()

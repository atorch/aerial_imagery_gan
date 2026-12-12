import numpy as np

from constants import BATCH_SIZE, N_LABEL_CLASSES, PATCH_SHAPE


def transform(x):

    # TODO Map [0, 255] to [-1, 1]
    return 2 * x / 255 - 1


def inverse_transform(z):

    return (z + 1) * 255 / 2


def get_naip_patch_generator(naip_scenes):

    while True:

        shape_pixels = (BATCH_SIZE,) + PATCH_SHAPE
        shape_labels = (BATCH_SIZE, ) + PATCH_SHAPE[:2] + (N_LABEL_CLASSES,)

        # TODO Get dtype from naip_scenes?  Pass it in as an arg?
        batch_pixels = np.empty(shape_pixels, dtype=np.float32)
        batch_labels = np.empty(shape_labels, dtype=np.float32)

        scene_indices = np.random.choice(range(len(naip_scenes)), size=BATCH_SIZE)

        for batch_index, scene_index in enumerate(scene_indices):

            naip_pixels = naip_scenes[scene_index]["pixels"]
            naip_labels = naip_scenes[scene_index]["labels"]

            # Note: PATCH_SHAPE is band last, i.e. (dim0, dim1, band)
            dim0_start = np.random.choice(range(naip_pixels.shape[0] - PATCH_SHAPE[0]))
            dim1_start = np.random.choice(range(naip_pixels.shape[1] - PATCH_SHAPE[1]))

            dim0_end = dim0_start + PATCH_SHAPE[0]
            dim1_end = dim1_start + PATCH_SHAPE[1]

            batch_pixels[batch_index] = naip_pixels[dim0_start:dim0_end, dim1_start:dim1_end]
            batch_labels[batch_index] = naip_labels[dim0_start:dim0_end, dim1_start:dim1_end]

        # TODO Does this have to yield a list?  Could be cleaner to yield a dict and use the keys
        yield [batch_pixels, batch_labels]

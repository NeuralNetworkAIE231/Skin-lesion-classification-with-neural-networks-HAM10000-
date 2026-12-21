"""Grad-CAM for the project's sequential CNN and nested VGG16 architectures."""
import numpy as np
import tensorflow as tf
from PIL import Image
from src.data import load_image, preprocess_for_model


def heatmap(model, x, class_index=None):
    """Compute positive class-logit gradients at the final convolution feature map."""
    base = next((l for l in model.layers if isinstance(l, tf.keras.Model)), None)
    layers = base.layers if base is not None else model.layers
    idx = max(i for i, layer in enumerate(layers) if isinstance(layer, tf.keras.layers.Conv2D))
    extractor = tf.keras.Model(base.input if base is not None else model.input, layers[idx].output)
    features = extractor(x, training=False)
    tail = list(layers[idx + 1:])
    if base is not None:
        tail += list(model.layers[model.layers.index(base) + 1:])
    with tf.GradientTape() as tape:
        tape.watch(features)
        z = features
        for layer in tail[:-1]:
            z = layer(z, training=False)
        # The last Dense layer is softmax: use its pre-softmax class score.
        dense = tail[-1]
        logits = tf.linalg.matmul(z, dense.kernel) + dense.bias
        k = int(tf.argmax(logits[0])) if class_index is None else int(class_index)
        score = logits[:, k]
    grads = tape.gradient(score, features)
    if grads is None:
        raise RuntimeError('No gradient path to convolution features')
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))[0]
    return tf.math.divide_no_nan(cam, tf.reduce_max(cam)).numpy()


def explain_image(path, cfg, model, class_index=None):
    """Return an RGB overlay; heatmaps are model explanations, not lesion segmentation."""
    from matplotlib import colormaps
    x = preprocess_for_model(load_image(str(path), cfg['data']['image_size'])[None, ...], cfg)
    cam = heatmap(model, x, class_index)
    with Image.open(path) as source:
        rgb = source.convert('RGB')
        rgb.thumbnail((640, 640))
    scaled = Image.fromarray(np.uint8(cam * 255)).resize(rgb.size, Image.Resampling.BILINEAR)
    strength = np.asarray(scaled, dtype=np.float32) / 255
    colors = colormaps['inferno'](strength)[..., :3] * 255
    alpha = (0.60 * strength)[..., None]
    return Image.fromarray(np.uint8(np.asarray(rgb) * (1 - alpha) + colors * alpha))

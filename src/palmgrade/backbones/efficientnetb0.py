import tensorflow as tf


def build(weights="imagenet"):
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights=weights, input_shape=(224, 224, 3))
    # TensorFlow 2.10 can retain a tensor as the scale in EfficientNet's
    # preprocessing layer. Convert its config values to JSON-compatible lists
    # for HDF5 serialization while preserving the numerical transformation.
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.Rescaling):
            for attr in ("scale", "offset"):
                value = getattr(layer, attr)
                if tf.is_tensor(value):
                    setattr(layer, attr, value.numpy().tolist())
    return base

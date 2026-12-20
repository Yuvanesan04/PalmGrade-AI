import tensorflow as tf


def build(weights="imagenet"):
    return tf.keras.applications.MobileNetV2(include_top=False, weights=weights, input_shape=(224, 224, 3))

"""ImageNet transfer learning models accepting RGB float32 in [0,255]."""
import tensorflow as tf
from .backbones import resnet50, mobilenetv2, efficientnetb0

MODEL_NAMES = ("resnet50", "mobilenetv2", "efficientnetb0")


@tf.keras.utils.register_keras_serializable(package="PalmGrade")
class ApplicationPreprocessing(tf.keras.layers.Layer):
    def __init__(self, backbone, **kwargs):
        super().__init__(**kwargs)
        self.backbone = backbone

    def call(self, inputs):
        if self.backbone == "resnet50":
            return tf.keras.applications.resnet50.preprocess_input(inputs)
        if self.backbone == "mobilenetv2":
            return tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
        return inputs

    def get_config(self):
        return {**super().get_config(), "backbone": self.backbone}


def build_model(name, weights="imagenet", dropout=0.3):
    constructors = {
        "resnet50": resnet50.build,
        "mobilenetv2": mobilenetv2.build,
        "efficientnetb0": efficientnetb0.build,
    }
    if name not in constructors:
        raise ValueError(f"Unknown model: {name}")
    base = constructors[name](weights=weights)
    base.trainable = False
    inputs = tf.keras.Input((224, 224, 3), name="rgb_0_255")
    x = ApplicationPreprocessing(name, name="application_preprocessing")(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(5, activation="softmax", dtype="float32", name="probabilities")(x)
    return tf.keras.Model(inputs, outputs, name=name), base


def unfreeze_tail(base, fraction=0.3):
    base.trainable = True
    cutoff = int(len(base.layers) * (1 - fraction))
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cutoff and not isinstance(layer, tf.keras.layers.BatchNormalization)


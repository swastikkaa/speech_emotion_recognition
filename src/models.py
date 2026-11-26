"""Keras versions of the paper's networks.

Model 1 / Model 2 (Fig. 5, Sec. 4.1) - identical, only the input feature differs:
    4 x [Conv1D(k=5, s=1) -> BatchNorm -> ReLU -> MaxPool(2, s=2)]  filters 8,16,32,62
    -> Dropout 0.3 -> FC 120 -> Dropout 0.2 -> FC n_classes -> softmax

Model 3 (Fig. 6, Sec. 4.2) - two branches (MFCC, MFMC), each:
    4 conv blocks (8,16,32,64) -> FC 120 -> Dropout 0.5 -> FC 60
    concat(60+60) -> FC 30 -> Dropout 0.2 -> FC 15 -> Dropout 0.2 -> FC n_classes -> softmax

Conv layers use 'valid' padding (MATLAB convolution1dLayer default). The paper
does not say whether the FC layers have an activation; we use ReLU on hidden FCs.
"""
from tensorflow import keras
from tensorflow.keras import layers

FILTERS_M12 = (8, 16, 32, 62)   # Fig. 5 / text
FILTERS_M3 = (8, 16, 32, 64)    # Fig. 6


PADDING = "valid"   # overridable from train.py for ablations / improvements
L2 = 0.0
INPUT_NOISE = 0.0   # std of Gaussian noise added to the (z-scored) input during training only


def _reg():
    return keras.regularizers.l2(L2) if L2 else None


def _conv_stack(x, filters, prefix):
    if INPUT_NOISE:
        x = layers.GaussianNoise(INPUT_NOISE, name=f"{prefix}noise")(x)
    for i, f in enumerate(filters, 1):
        x = layers.Conv1D(f, 5, strides=1, padding=PADDING, kernel_regularizer=_reg(),
                          name=f"{prefix}conv{i}")(x)
        x = layers.BatchNormalization(name=f"{prefix}bn{i}")(x)
        x = layers.ReLU(name=f"{prefix}relu{i}")(x)
        x = layers.MaxPooling1D(2, strides=2, name=f"{prefix}pool{i}")(x)
    return layers.Flatten(name=f"{prefix}flat")(x)


def build_single(n_features, n_classes, name="model"):
    """Model 1 (MFCC input) or Model 2 (MFMC input)."""
    inp = keras.Input((n_features, 1), name="features")
    x = _conv_stack(inp, FILTERS_M12, "")
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(120, activation="relu", kernel_regularizer=_reg(), name="fc1")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation="softmax", name="fc2")(x)
    return keras.Model(inp, out, name=name)


def build_concat(n_features, n_classes, name="model3"):
    """Model 3: concatenation of an MFCC branch and an MFMC branch."""
    branches, inputs = [], []
    for feat in ("mfcc", "mfmc"):
        inp = keras.Input((n_features, 1), name=feat)
        x = _conv_stack(inp, FILTERS_M3, f"{feat}_")
        x = layers.Dense(120, activation="relu", kernel_regularizer=_reg(), name=f"{feat}_fc1")(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(60, activation="relu", kernel_regularizer=_reg(), name=f"{feat}_fc2")(x)
        inputs.append(inp)
        branches.append(x)
    x = layers.Concatenate(name="concat")(branches)
    x = layers.Dense(30, activation="relu", name="fc3")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(15, activation="relu", name="fc4")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation="softmax", name="fc5")(x)
    return keras.Model(inputs, out, name=name)

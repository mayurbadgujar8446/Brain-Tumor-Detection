"""Pure NumPy + h5py inference and analytical Grad-CAM for model.h5.

Used automatically as a fallback when TensorFlow's native DLL cannot be loaded
(for example, when blocked by Windows Application Control / Smart App Control).
Implements the exact VGG16 + Flatten + Dense(128, relu) + Dense(4, softmax)
architecture saved in model.h5.
"""

import h5py
import numpy as np


_VGG_BLOCKS = [
    ("block1_conv1", "block1_conv2"),
    ("block2_conv1", "block2_conv2"),
    ("block3_conv1", "block3_conv2", "block3_conv3"),
    ("block4_conv1", "block4_conv2", "block4_conv3"),
    ("block5_conv1", "block5_conv2", "block5_conv3"),
]


def _im2col_3x3_same(x):
    """Extracts 3x3 patches with 'same' padding from (H, W, C) -> (H*W, 9*C)."""
    h, w, c = x.shape
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant")
    # Build contiguous (H, W, 3, 3, C) via strided view reshaped for BLAS matmul.
    s0, s1, s2 = padded.strides
    view = np.lib.stride_tricks.as_strided(
        padded,
        shape=(h, w, 3, 3, c),
        strides=(s0, s1, s0, s1, s2),
    )
    return view.reshape(h * w, 9 * c)


def _conv2d_relu_same(x, kernel, bias):
    """3x3 Conv2D (stride=1, padding='same') + bias + ReLU on (H, W, C)."""
    h, w, _ = x.shape
    out_c = kernel.shape[3]
    cols = _im2col_3x3_same(x)
    k_mat = kernel.reshape(-1, out_c)
    out = cols @ k_mat + bias
    np.maximum(out, 0.0, out=out)
    return out.reshape(h, w, out_c)


def _maxpool2d_2x2(x, return_mask=False):
    """2x2 MaxPooling2D (stride=2, padding='valid') on (H, W, C)."""
    h, w, c = x.shape
    oh, ow = h // 2, w // 2
    reshaped = x[: oh * 2, : ow * 2, :].reshape(oh, 2, ow, 2, c)
    # Transpose to (oh, ow, c, 4) for fast max (and argmax if needed)
    patches = reshaped.transpose(0, 2, 4, 1, 3).reshape(oh, ow, c, 4)
    out = patches.max(axis=-1)
    if not return_mask:
        return out
    argmax = patches.argmax(axis=-1)
    return out, argmax


def _maxpool2d_2x2_backward(d_out, argmax, input_shape):
    """Exact backward pass through 2x2 MaxPooling2D matching TF first-max tie breaking."""
    h, w, c = input_shape
    oh, ow = d_out.shape[0], d_out.shape[1]
    d_patches = np.zeros((oh, ow, c, 4), dtype=np.float32)
    idx_oh, idx_ow, idx_c = np.ogrid[:oh, :ow, :c]
    d_patches[idx_oh, idx_ow, idx_c, argmax] = d_out
    d_in = np.zeros((h, w, c), dtype=np.float32)
    d_in[: oh * 2, : ow * 2, :] = d_patches.reshape(oh, ow, c, 2, 2).transpose(0, 3, 1, 4, 2).reshape(oh * 2, ow * 2, c)
    return d_in


def _softmax(logits):
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class NumPyBrainTumorModel:
    """Keras-compatible subset wrapping VGG16 + classifier weights from model.h5."""

    def __init__(self, model_path):
        self.model_path = model_path
        self.conv_weights = {}
        with h5py.File(model_path, "r") as f:
            mw = f["model_weights"]
            vgg = mw["vgg16"]
            for block in _VGG_BLOCKS:
                for layer_name in block:
                    grp = vgg[layer_name]
                    self.conv_weights[layer_name] = (
                        np.asarray(grp["kernel"], dtype=np.float32),
                        np.asarray(grp["bias"], dtype=np.float32),
                    )
            self.dense1_w = np.asarray(mw["dense/sequential/dense/kernel"], dtype=np.float32)
            self.dense1_b = np.asarray(mw["dense/sequential/dense/bias"], dtype=np.float32)
            self.dense2_w = np.asarray(mw["dense_1/sequential/dense_1/kernel"], dtype=np.float32)
            self.dense2_b = np.asarray(mw["dense_1/sequential/dense_1/bias"], dtype=np.float32)

    def _forward_with_cache(self, img_single):
        x = np.asarray(img_single, dtype=np.float32)
        conv_out = None
        pool5_argmax = None
        for b_idx, block in enumerate(_VGG_BLOCKS):
            for layer_name in block:
                k, b = self.conv_weights[layer_name]
                x = _conv2d_relu_same(x, k, b)
            if b_idx == len(_VGG_BLOCKS) - 1:
                conv_out = x
                x, pool5_argmax = _maxpool2d_2x2(x, return_mask=True)
            else:
                x = _maxpool2d_2x2(x, return_mask=False)

        flat = x.reshape(-1)
        h1_pre = flat @ self.dense1_w + self.dense1_b
        h1 = np.maximum(h1_pre, 0.0)
        logits = h1 @ self.dense2_w + self.dense2_b
        probs = _softmax(logits)
        return probs, conv_out, pool5_argmax, h1_pre

    def predict(self, img_batch, verbose=0):
        batch = np.asarray(img_batch, dtype=np.float32)
        results = [self._forward_with_cache(img)[0] for img in batch]
        return np.stack(results, axis=0)

    def compute_gradcam(self, img_batch, class_index=None):
        """Computes normalized 8x8 Grad-CAM heatmap matching gradcam.py."""
        img_single = np.asarray(img_batch[0], dtype=np.float32)
        probs, conv_out, pool5_argmax, h1_pre = self._forward_with_cache(img_single)

        if class_index is None:
            class_index = int(np.argmax(probs))

        # loss = probs[class_index] (softmax probability, matching gradcam.py)
        p_c = float(probs[class_index])
        d_logits = -p_c * probs
        d_logits[class_index] += p_c

        d_h1 = d_logits @ self.dense2_w.T
        d_h1_pre = d_h1 * (h1_pre > 0.0)
        d_flat = d_h1_pre @ self.dense1_w.T
        d_pool5 = d_flat.reshape(4, 4, 512)
        grads = _maxpool2d_2x2_backward(d_pool5, pool5_argmax, conv_out.shape)

        pooled_grads = np.mean(grads, axis=(0, 1))
        heatmap = np.sum(pooled_grads * conv_out, axis=-1)
        heatmap = np.maximum(heatmap, 0.0)
        max_heat = float(np.max(heatmap))
        if max_heat > 0.0:
            heatmap = heatmap / max_heat
        return heatmap, probs

import os
import numpy as np
from PIL import Image
import matplotlib

if os.environ.get("FORCE_NUMPY_BACKEND", "").lower() in ("1", "true", "yes"):
    tf = None
    Model = None
    HAS_TF = False
else:
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Model
        HAS_TF = True
    except ImportError:
        tf = None
        Model = None
        HAS_TF = False


class GradCAMExplainer:
    """
    Computes Gradient-weighted Class Activation Mapping (Grad-CAM)
    for the brain tumor VGG-based sequential architecture.
    Uses TensorFlow when available, or falls back to analytical NumPy gradients.
    """
    def __init__(self, model):
        self.model = model
        self.use_numpy = hasattr(model, 'compute_gradcam') or not HAS_TF

        if not self.use_numpy:
            self.vgg = model.get_layer('vgg16')
            self.last_conv_layer = self.vgg.get_layer('block5_conv3')
            self.pool_layer = self.vgg.get_layer('block5_pool')

            # Feature extractor up to last conv layer
            self.conv_model = Model(
                inputs=self.vgg.input,
                outputs=self.last_conv_layer.output,
                name='gradcam_conv_extractor'
            )

            # Classifier layers after the last conv layer
            conv_in = tf.keras.Input(shape=self.last_conv_layer.output.shape[1:])
            x = self.pool_layer(conv_in)
            for layer in self.model.layers[1:]:
                x = layer(x)
            self.classifier_model = Model(
                inputs=conv_in,
                outputs=x,
                name='gradcam_classifier'
            )

    def generate_heatmap(self, image_path, output_path=None, class_index=None, alpha=0.45):
        """
        Generates a Grad-CAM heatmap overlay on the original MRI image.
        
        Args:
            image_path (str): Path to the input MRI scan image.
            output_path (str, optional): Path where overlay image should be saved.
            class_index (int, optional): Target class index. If None, uses top prediction.
            alpha (float): Heatmap overlay blend intensity (0.0 - 1.0).
            
        Returns:
            str: Path to the saved heatmap overlay image.
        """
        # Load and preprocess image
        orig_pil = Image.open(image_path).convert('RGB')
        resized_pil = orig_pil.resize((128, 128))
        img_array = np.array(resized_pil, dtype=np.float32) / 255.0
        img_tensor = np.expand_dims(img_array, axis=0)

        if self.use_numpy:
            heatmap, _ = self.model.compute_gradcam(img_tensor, class_index=class_index)
        else:
            # Compute gradients with GradientTape
            with tf.GradientTape() as tape:
                conv_outputs = self.conv_model(img_tensor)
                tape.watch(conv_outputs)
                preds = self.classifier_model(conv_outputs)
                
                if class_index is None:
                    class_index = int(tf.argmax(preds[0]))
                    
                loss = preds[:, class_index]

            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

            # Weighted combination of activation maps
            heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1).numpy()
            heatmap = np.maximum(heatmap, 0)
            max_heat = np.max(heatmap)
            if max_heat > 0:
                heatmap = heatmap / max_heat

        # Upscale heatmap to original image dimensions
        heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize(
            orig_pil.size,
            resample=Image.Resampling.BILINEAR
        )
        heatmap_norm = np.array(heatmap_img, dtype=np.float32) / 255.0

        # Apply Jet colormap
        cmap = matplotlib.colormaps['jet']
        heatmap_colored = cmap(heatmap_norm)[:, :, :3]
        heatmap_colored = np.uint8(255 * heatmap_colored)

        # Blend original image with heatmap
        orig_arr = np.array(orig_pil, dtype=np.float32)
        blended = np.uint8(orig_arr * (1.0 - alpha) + heatmap_colored * alpha)
        blended_pil = Image.fromarray(blended)

        if output_path is None:
            dirname, fname = os.path.split(image_path)
            output_path = os.path.join(dirname, f"heatmap_{fname}")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        blended_pil.save(output_path, quality=95)
        return output_path

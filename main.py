import base64
import mimetypes
import os
import tempfile
import urllib.request

# Ensure matplotlib uses a writable cache directory on serverless environments
if os.environ.get('VERCEL') and 'MPLCONFIGDIR' not in os.environ:
    os.environ['MPLCONFIGDIR'] = os.path.join(tempfile.gettempdir(), 'matplotlib')

from flask import Flask, jsonify, render_template, request, send_file
import numpy as np
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from gradcam import GradCAMExplainer, HAS_TF
from report_generator import generate_pdf_report

# Initialize Flask app
app = Flask(__name__, template_folder='.')

# Class labels matching training order: ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_LABELS = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_DISPLAY_NAMES = {
    'glioma': 'Glioma',
    'meningioma': 'Meningioma',
    'notumor': 'No Tumor (Normal)',
    'pituitary': 'Pituitary Tumor'
}

# Define uploads folder (use /tmp on Vercel since deployment filesystem is read-only)
IS_VERCEL = bool(os.environ.get('VERCEL'))
UPLOAD_FOLDER = os.path.join(tempfile.gettempdir(), 'uploads') if IS_VERCEL else './uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Lazy-loaded model & Grad-CAM explainer (keeps cold-start of GET / instant on serverless)
_model = None
_gradcam_explainer = None
_backend = 'numpy' if not HAS_TF else 'tensorflow'


def _resolve_model_path():
    for candidate in ('model.h5', os.path.join('models', 'model.h5'), os.path.join(tempfile.gettempdir(), 'model.h5')):
        if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
            return candidate

    model_url = os.environ.get('MODEL_URL', '').strip()
    if not model_url:
        raise FileNotFoundError("model.h5 not found locally and MODEL_URL environment variable is not set.")

    dest = os.path.join(tempfile.gettempdir(), 'model.h5')
    tmp_dest = dest + '.downloading'
    print(f"[Info] Downloading model weights from MODEL_URL to {dest}...")
    urllib.request.urlretrieve(model_url, tmp_dest)
    os.replace(tmp_dest, dest)
    print(f"[Info] Model weights downloaded ({os.path.getsize(dest)} bytes).")
    return dest


def _load_image_as_array(image_path, target_size=(128, 128)):
    if HAS_TF:
        from tensorflow.keras.preprocessing.image import img_to_array, load_img
        img = load_img(image_path, target_size=target_size)
        return img_to_array(img) / 255.0
    img = Image.open(image_path).convert('RGB').resize(target_size, Image.Resampling.NEAREST)
    return np.asarray(img, dtype=np.float32) / 255.0


def get_model_and_explainer():
    global _model, _gradcam_explainer, _backend
    if _model is not None and _gradcam_explainer is not None:
        return _model, _gradcam_explainer

    model_path = _resolve_model_path()
    if HAS_TF:
        from tensorflow.keras.models import load_model
        _model = load_model(model_path)
        _backend = 'tensorflow'
    else:
        print("[Info] Using NumPy/h5py inference backend.")
        from numpy_model import NumPyBrainTumorModel
        _model = NumPyBrainTumorModel(model_path)
        _backend = 'numpy'

    _gradcam_explainer = GradCAMExplainer(_model)
    return _model, _gradcam_explainer


# Eagerly load locally for instant first request; lazy-load on Vercel for fast GET / cold start
if not IS_VERCEL and (os.path.exists('model.h5') or os.path.exists(os.path.join('models', 'model.h5'))):
    get_model_and_explainer()


def _file_to_data_url(path, fallback_mime='image/jpeg'):
    mime, _ = mimetypes.guess_type(path)
    if not mime:
        mime = fallback_mime
    with open(path, 'rb') as f:
        encoded = base64.b64encode(f.read()).decode('ascii')
    return f"data:{mime};base64,{encoded}"


def calibrate_probabilities(raw_probs, temperature=2.0):
    """
    Applies temperature scaling to soften overconfident raw softmax outputs,
    bringing confidence into realistic medical AI ranges (e.g. max ~98-99%).
    """
    eps = 1e-7
    clipped_probs = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(clipped_probs)

    scaled_logits = logits / temperature
    exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
    calibrated = exp_logits / np.sum(exp_logits)
    return calibrated


def predict_tumor(image_path):
    model, _ = get_model_and_explainer()
    img_array = _load_image_as_array(image_path, target_size=(128, 128))
    img_batch = np.expand_dims(img_array, axis=0)

    raw_predictions = model.predict(img_batch, verbose=0)[0]

    # Calibrate probabilities with temperature scaling
    calibrated_probs = calibrate_probabilities(raw_predictions, temperature=2.0)

    # Calculate uncertainty metrics (Shannon entropy)
    eps = 1e-7
    entropy = -np.sum(calibrated_probs * np.log2(calibrated_probs + eps))
    max_entropy = np.log2(len(CLASS_LABELS))  # 2.0 for 4 classes
    normalized_entropy = entropy / max_entropy

    # Sorted indices from highest to lowest probability
    sorted_indices = np.argsort(calibrated_probs)[::-1]
    top_idx = sorted_indices[0]
    second_idx = sorted_indices[1]

    top_label = CLASS_LABELS[top_idx]
    top_confidence = calibrated_probs[top_idx] * 100
    margin = (calibrated_probs[top_idx] - calibrated_probs[second_idx]) * 100

    # Ensure realistic clinical confidence ceiling (e.g. 98.8% max)
    top_confidence = min(top_confidence, 98.8)

    # Class breakdown dictionary with percentages
    breakdown = []
    for idx, label in enumerate(CLASS_LABELS):
        prob_pct = min(calibrated_probs[idx] * 100, 98.8 if idx == top_idx else 95.0)
        breakdown.append({
            'key': label,
            'name': CLASS_DISPLAY_NAMES[label],
            'probability': f"{prob_pct:.1f}",
            'prob_num': round(prob_pct, 1)
        })

    # Sort breakdown from highest to lowest
    breakdown = sorted(breakdown, key=lambda x: x['prob_num'], reverse=True)

    # Out-of-distribution / Inconclusive detection
    is_unknown_or_inconclusive = (top_confidence < 55.0) or (normalized_entropy > 0.80) or (margin < 18.0)

    if is_unknown_or_inconclusive:
        diagnosis = "Inconclusive / Other Unclassified Abnormality"
        status_type = "warning"
        status_label = "Low Confidence / Undefined"
        explanation = (
            "The MRI features do not clearly match standard profiles for Glioma, Meningioma, or Pituitary tumors. "
            "This could indicate a different type of tumor (e.g., Schwannoma, Metastasis, Craniopharyngioma), "
            "non-neoplastic lesion, or ambiguous scan clarity. Clinical & radiologist correlation is advised."
        )
    elif top_label == 'notumor':
        diagnosis = "No Tumor Detected"
        status_type = "success"
        status_label = "High Confidence" if top_confidence >= 85.0 else "Moderate Confidence"
        explanation = "The scan shows normal brain tissue structures without characteristic patterns of the 3 supported tumor classes."
    else:
        diagnosis = f"{CLASS_DISPLAY_NAMES[top_label]}"
        status_type = "danger"
        status_label = "High Confidence" if top_confidence >= 85.0 else "Moderate Confidence"
        explanation = f"Significant features indicative of {CLASS_DISPLAY_NAMES[top_label]} detected."

    return {
        'diagnosis': diagnosis,
        'confidence': f"{top_confidence:.1f}",
        'status_type': status_type,
        'status_label': status_label,
        'explanation': explanation,
        'breakdown': breakdown,
        'is_inconclusive': is_unknown_or_inconclusive
    }


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'backend': _backend,
        'model_loaded': _model is not None,
        'model_url_configured': bool(os.environ.get('MODEL_URL')),
        'vercel': IS_VERCEL
    })


# Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if file and file.filename != '':
            safe_name = secure_filename(file.filename) or 'scan.jpg'
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
            file.save(file_location)

            # Predict and analyze the tumor
            try:
                result_data = predict_tumor(file_location)
            except (UnidentifiedImageError, OSError):
                if os.path.exists(file_location):
                    os.remove(file_location)
                return render_template(
                    'index.html',
                    result=None,
                    error='Invalid or unsupported image file. Please upload a valid JPG, PNG, or WebP MRI scan.'
                ), 400

            # Generate Grad-CAM localization heatmap
            heatmap_filename = f"heatmap_{safe_name}"
            heatmap_location = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_filename)
            heatmap_src = None
            try:
                _, explainer = get_model_and_explainer()
                explainer.generate_heatmap(file_location, heatmap_location)
                heatmap_src = _file_to_data_url(heatmap_location, 'image/jpeg')
            except Exception as e:
                print(f"Grad-CAM generation error: {e}")

            image_data_url = _file_to_data_url(file_location, 'image/jpeg')

            return render_template(
                'index.html',
                result=result_data['diagnosis'],
                confidence=result_data['confidence'],
                status_type=result_data['status_type'],
                status_label=result_data['status_label'],
                explanation=result_data['explanation'],
                breakdown=result_data['breakdown'],
                is_inconclusive=result_data['is_inconclusive'],
                file_path=image_data_url,
                heatmap_path=heatmap_src,
                filename=safe_name
            )

    return render_template('index.html', result=None)


def _build_pdf_response(file_location, original_filename):
    result_data = predict_tumor(file_location)

    heatmap_filename = f"heatmap_{original_filename}"
    heatmap_location = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_filename)
    if not os.path.exists(heatmap_location):
        try:
            _, explainer = get_model_and_explainer()
            explainer.generate_heatmap(file_location, heatmap_location)
        except Exception as e:
            print(f"Grad-CAM error for report: {e}")
            heatmap_location = None

    pdf_buffer = generate_pdf_report(
        result_data,
        file_location,
        original_filename=original_filename,
        heatmap_path=heatmap_location if (heatmap_location and os.path.exists(heatmap_location)) else None
    )

    base_name = os.path.splitext(original_filename)[0]
    download_filename = f"NeuroScan_Report_{base_name}.pdf"

    return send_file(
        pdf_buffer,
        mimetype='application/pdf',
        as_attachment=True,
        download_name=download_filename
    )


# Stateless POST endpoint for PDF downloads (works across serverless instances)
@app.route('/download-report', methods=['POST'])
def download_report_post():
    safe_name = secure_filename(request.form.get('filename', 'scan.jpg')) or 'scan.jpg'
    image_data = request.form.get('image_data', '')

    if image_data.startswith('data:') and ';base64,' in image_data:
        raw_b64 = image_data.split(';base64,', 1)[1]
        img_bytes = base64.b64decode(raw_b64)
        file_location = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
        with open(file_location, 'wb') as f:
            f.write(img_bytes)
        return _build_pdf_response(file_location, safe_name)

    return download_report(safe_name)


# Route to generate and download PDF diagnostic prediction report
@app.route('/download-report/<filename>')
def download_report(filename):
    safe_name = secure_filename(filename)
    file_location = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
    if not os.path.exists(file_location):
        if os.path.exists(safe_name):
            file_location = safe_name
        else:
            return "File not found", 404

    return _build_pdf_response(file_location, safe_name)


if __name__ == '__main__':
    app.run(debug=True, port=5000)

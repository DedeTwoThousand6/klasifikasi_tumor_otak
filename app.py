import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__)

# Konfigurasi
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
IMG_SIZE = 150

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max 16MB

# Pastikan folder upload ada
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Model dan Class Names
MODEL_PATH = 'model/brain_tumor_cnn.h5'
CLASSES_PATH = 'model/classes.json'

model = None
class_names = []

try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model berhasil dimuat.")
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH, 'r') as f:
            class_names = json.load(f)
            print(f"Kelas dimuat: {class_names}")
except Exception as e:
    print(f"Error loading model: {e}")

# Mapping info medis berdasarkan kelas
TUMOR_INFO = {
    'glioma_tumor': {
        'label': 'Tumor Glioma',
        'color': '#ff4d4f',
        'description': 'Glioma adalah jenis tumor yang terjadi di otak dan sumsum tulang belakang. Glioma dimulai di sel penyokong yang lengket (sel glial) yang mengelilingi sel saraf dan membantu fungsinya.',
        'recommendation': 'Segera konsultasikan dengan ahli saraf atau ahli onkologi untuk penanganan lebih lanjut (seperti operasi atau terapi radiasi).'
    },
    'meningioma_tumor': {
        'label': 'Tumor Meningioma',
        'color': '#faad14',
        'description': 'Meningioma adalah tumor yang muncul dari meninges — selaput yang mengelilingi otak dan sumsum tulang belakang Anda.',
        'recommendation': 'Banyak meningioma tumbuh sangat lambat, namun tetap memerlukan pemantauan ketat oleh dokter spesialis saraf.'
    },
    'pituitary_tumor': {
        'label': 'Tumor Pituitary (Hipofisis)',
        'color': '#13c2c2',
        'description': 'Tumor hipofisis adalah pertumbuhan sel abnormal yang terbentuk di kelenjar pituitari Anda (kelenjar di dasar otak). Beberapa dapat menyebabkan kelebihan produksi hormon.',
        'recommendation': 'Diperlukan tes darah/endokrinologis tambahan. Mayoritas adalah tumor jinak yang dapat diobati.'
    },
    'no_tumor': {
        'label': 'Tidak Ada Tumor',
        'color': '#52c41a',
        'description': 'Hasil pemindaian tidak menunjukkan adanya tanda-tanda pertumbuhan tumor yang abnormal pada jaringan otak.',
        'recommendation': 'Pertahankan gaya hidup sehat. Jika Anda memiliki keluhan sakit kepala berat, tetap konsultasikan dengan dokter.'
    }
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_and_predict(filepath):
    if model is None:
        return None, "Model belum dilatih atau tidak ditemukan."
        
    try:
        # Load and preprocess image
        img = tf.keras.utils.load_img(filepath, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0) # Create a batch
        
        # Predict
        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0]) # Opsional jika model terakhir sudah softmax
        
        # Karena di model kita menggunakan softmax layer terakhir, 
        # predictions[0] sudah berupa probabilitas.
        probs = predictions[0]
        
        class_idx = np.argmax(probs)
        predicted_class_key = class_names[class_idx]
        confidence = float(probs[class_idx]) * 100
        
        # Confidence untuk semua kelas
        confidence_scores = {class_names[i]: float(probs[i]) * 100 for i in range(len(class_names))}
        
        return {
            'predicted_class': predicted_class_key,
            'confidence': confidence,
            'confidence_scores': confidence_scores,
            'info': TUMOR_INFO.get(predicted_class_key, {})
        }, None
    except Exception as e:
        return None, str(e)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'Tidak ada file yang dipilih'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        result, error = process_and_predict(filepath)
        
        if error:
            return jsonify({'error': f'Gagal memproses gambar: {error}'}), 500
            
        return jsonify({
            'success': True,
            'result': result,
            'image_url': f'/static/uploads/{filename}'
        })
        
    return jsonify({'error': 'Format file tidak didukung. Gunakan PNG, JPG, atau JPEG'}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

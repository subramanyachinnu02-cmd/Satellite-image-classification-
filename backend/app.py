import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from ml_model import predict_terrain, detect_structures, get_defense_analysis

app = Flask(__name__, template_folder='../templates', static_folder='../static')
app.config['UPLOAD_FOLDER'] = '../static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # --- Image Processing using OpenCV ---
        img = cv2.imread(filepath)
        if img is None:
             return jsonify({'error': 'Invalid image format'}), 400
             
        # 1. Resize for consistency
        img_resized = cv2.resize(img, (256, 256))
        # 2. Noise Reduction (Gaussian Blur)
        img_denoised = cv2.GaussianBlur(img_resized, (5, 5), 0)
        # 3. Contrast Enhancement (Histogram Equalization on Y channel)
        img_yuv = cv2.cvtColor(img_denoised, cv2.COLOR_BGR2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        img_enhanced = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
        
        # Save processed image to display it back
        processed_filename = 'proc_' + filename
        processed_filepath = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)
        cv2.imwrite(processed_filepath, img_enhanced)
        
        # --- ML Prediction & Structure Detection ---
        terrain_class, confidence = predict_terrain(img_enhanced)
        detected_structures = detect_structures(img_enhanced)
        defense_analysis = get_defense_analysis(terrain_class, detected_structures)
        
        return jsonify({
            'success': True,
            'original_image': f'/static/uploads/{filename}',
            'processed_image': f'/static/uploads/{processed_filename}',
            'terrain_type': terrain_class,
            'confidence': float(confidence),
            'structures': detected_structures,
            'analysis': defense_analysis
        })

if __name__ == '__main__':
    app.run(debug=True, port=5000)

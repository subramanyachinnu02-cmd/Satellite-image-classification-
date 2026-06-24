from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import sqlite3
import os
from datetime import datetime

# Import ML functions
from ml_model import process_image, process_video

app = Flask(__name__)
app.config['SECRET_KEY'] = 'bel_secret_key_2026'
DATABASE = 'instance/bel_system.db'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB limit

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join('static', 'img'), exist_ok=True)
os.makedirs('instance', exist_ok=True)

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS user (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        conn.execute('''
            CREATE TABLE IF NOT EXISTS report (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                terrain_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                analysis TEXT NOT NULL,
                date_created TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Check if admin user exists
        cur = conn.cursor()
        cur.execute("SELECT * FROM user WHERE username = ?", ('bel_admin',))
        if cur.fetchone() is None:
            hashed_pw = generate_password_hash('bel@123', method='pbkdf2:sha256')
            cur.execute("INSERT INTO user (username, password) VALUES (?, ?)", ('bel_admin', hashed_pw))
        conn.commit()

init_db()

@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        conn = get_db()
        user = conn.execute('SELECT * FROM user WHERE username = ?', (username,)).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            return redirect(url_for('home'))
        else:
            flash('Invalid Employee ID or Password. Please try again.', 'danger')
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/home')
def home():
    if 'user_id' not in session: return redirect(url_for('login'))
    return render_template('home.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session: return redirect(url_for('login'))
    
    conn = get_db()
    reports = conn.execute('SELECT * FROM report ORDER BY date_created DESC LIMIT 10').fetchall()
    total_images = conn.execute("SELECT COUNT(*) FROM report WHERE file_type='image'").fetchone()[0]
    total_videos = conn.execute("SELECT COUNT(*) FROM report WHERE file_type='video'").fetchone()[0]
    conn.close()
    
    # Calculate realistic percentages based on uploads (max 100)
    image_pct = min(total_images, 100)
    video_pct = min(total_videos, 100)
    avg_confidence = 92.4 # Placeholder for aggregate query
    
    return render_template('dashboard.html', reports=reports, total_images=total_images, total_videos=total_videos, image_pct=image_pct, video_pct=video_pct)

@app.route('/classification')
def classification():
    if 'user_id' not in session: return redirect(url_for('login'))
    return render_template('classification.html')

@app.route('/reports')
def reports():
    if 'user_id' not in session: return redirect(url_for('login'))
    conn = get_db()
    all_reports = conn.execute('SELECT * FROM report ORDER BY date_created DESC').fetchall()
    conn.close()
    return render_template('reports.html', reports=all_reports)

@app.route('/profile')
def profile():
    if 'user_id' not in session: return redirect(url_for('login'))
    conn = get_db()
    total_uploads = conn.execute('SELECT COUNT(*) FROM report').fetchone()[0]
    conn.close()
    return render_template('profile.html', total_uploads=total_uploads)

@app.route('/settings')
def settings():
    if 'user_id' not in session: return redirect(url_for('login'))
    return render_template('settings.html')

@app.route('/about')
def about():
    if 'user_id' not in session: return redirect(url_for('login'))
    return render_template('about.html')

@app.route('/contact')
def contact():
    if 'user_id' not in session: return redirect(url_for('login'))
    return render_template('contact.html')

@app.route('/help')
def help_page():
    if 'user_id' not in session: return redirect(url_for('login'))
    return render_template('help.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'user_id' not in session: return jsonify({'error': 'Unauthorized'}), 401
    if 'file' not in request.files: return jsonify({'error': 'No file uploaded'}), 400
        
    file = request.files['file']
    if file.filename == '': return jsonify({'error': 'No selected file'}), 400
        
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        ext = filename.rsplit('.', 1)[1].lower()
        if ext in ['jpg', 'jpeg', 'png']:
            result = process_image(filepath, filename)
        elif ext in ['mp4', 'avi', 'mov']:
            result = process_video(filepath, filename)
        else:
            return jsonify({'error': 'Unsupported file format'}), 400

        if 'success' in result and result['success']:
            conn = get_db()
            conn.execute(
                'INSERT INTO report (filename, file_type, terrain_type, confidence, analysis) VALUES (?, ?, ?, ?, ?)',
                (filename, result['type'], result['terrain_type'], result['confidence'], result['analysis'])
            )
            conn.commit()
            conn.close()
            
        return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

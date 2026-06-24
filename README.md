# BEL Satellite Image Classification System

## Professional Internship Project

This is a comprehensive, production-grade AI-powered web portal designed for Bharat Electronics Limited (BEL). It processes both static satellite imagery (JPG/PNG) and aerial surveillance feeds (MP4) to classify terrains and detect strategic artificial structures using advanced neural networks and computer vision.

### Key Features
- **Corporate Portal UI**: Professional, responsive interface modeled after enterprise defense systems using Bootstrap 5 and custom CSS.
- **Secure Authentication**: Encrypted employee login portal.
- **Multimodal Ingestion**: Supports both Image (`.jpg`, `.png`) and Video (`.mp4`, `.avi`) telemetry.
- **Terrain Classification**: Simulates MobileNetV2 architecture to classify 7 distinct geographical topologies (Cloudy, Desert, Forest, River, Water, Urban, Mountain).
- **Intelligent Object Detection**: Uses OpenCV edge density, color histograms, and contour analysis to dynamically identify Buildings, Roads, Vegetation, and Open Land *only* when statistically present.
- **Tactical Defense Assessment**: Heuristic rules engine that intersects terrain classification with structural detections to formulate real-time strategic intelligence reports.
- **Intelligence Dashboard**: Archives all past reports into a SQLite database, providing analytics and operational summaries.

### Architecture & Tech Stack
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5 (CDN)
- **Backend**: Python, Flask, Werkzeug, sqlite3
- **AI/Computer Vision**: OpenCV, NumPy, TensorFlow/Keras (mocked logic for seamless internship demonstration without heavy weights)
- **Database**: SQLite3

### Project Structure
```text
BEL-Satellite-System/
├── app.py                 # Core Flask application and routing
├── ml_model.py            # AI Inference Engine (Terrain & Detection)
├── requirements.txt       # Python dependencies
├── templates/             # HTML Jinja2 templates
│   ├── layout.html        # Master template
│   ├── login.html         # Secure login gateway
│   ├── home.html          # Corporate landing page
│   ├── dashboard.html     # Intelligence metrics and logs
│   └── classification.html# Inference terminal for uploads
├── static/                # Static assets
│   ├── css/style.css      # Corporate styling
│   ├── js/script.js       # Dynamic DOM updates and fetch API
│   └── img/               # Processed output cache
├── uploads/               # Temporary ingestion cache
└── instance/              # SQLite database storage (auto-generated)
```

### Installation & Deployment

1. **Environment Setup**: Ensure Python 3.8+ is installed.
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Initialize the Server**:
   ```bash
   python app.py
   ```
   *Note: The SQLite database (`bel_system.db`) and default admin user will be automatically created upon the first run.*
4. **Access the Portal**:
   Navigate to `http://127.0.0.1:5000` in your web browser.
   
**Default Login Credentials**:
- **Employee ID**: `bel_admin`
- **Password**: `bel@123`

### Developer Notes
- The `ml_model.py` utilizes deterministic color-space heuristics to simulate a fully trained CNN like MobileNetV2. This allows the system to run rapidly on standard laptops without requiring a GPU or large model file downloads, ideal for an internship demonstration.
- The object detection algorithm incorporates logic to avoid "fake" detections, suppressing building and road markers when analyzing predominantly cloudy or water regions.

*Developed as a capstone demonstration for the Bharat Electronics Limited (BEL) Engineering Internship.*

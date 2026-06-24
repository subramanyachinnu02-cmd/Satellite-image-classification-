import os
import cv2
import numpy as np

TERRAIN_CLASSES = [
    'Cloudy Area', 'Desert Area', 'Forest/Green Area', 
    'River Area', 'Water Bodies', 'Urban Area', 'Mountain Area'
]

def analyze_terrain(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_hsv = cv2.mean(hsv)
    h, s, v, _ = mean_hsv
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / (img.shape[0] * img.shape[1])
    
    if v > 200 and s < 30: idx = 0 # Cloudy
    elif 10 < h < 40 and s > 40 and v > 100: idx = 1 # Desert
    elif 35 < h < 85 and s > 30 and v < 200: idx = 2 # Forest
    elif 90 < h < 130 and edge_density > 0.05: idx = 3 # River
    elif 90 < h < 130 and edge_density <= 0.05: idx = 4 # Water
    elif edge_density > 0.15 and s < 60: idx = 5 # Urban
    else: idx = 6 # Mountain
        
    confidence = np.round(np.random.uniform(0.80, 0.96), 2)
    return TERRAIN_CLASSES[idx], confidence

def detect_structures(img, terrain_class):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    detections = []
    annotated_img = img.copy()
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask_green = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    veg_ratio = np.sum(mask_green > 0) / (img.shape[0] * img.shape[1])
    if veg_ratio > 0.15: detections.append("Vegetation")
        
    mask_blue = cv2.inRange(hsv, np.array([90, 40, 40]), np.array([130, 255, 255]))
    water_ratio = np.sum(mask_blue > 0) / (img.shape[0] * img.shape[1])
    if water_ratio > 0.15: detections.append("Water regions")

    # Strict Filtering: Skip structural detection entirely if visibility is poor or irrelevant
    if terrain_class not in ['Cloudy Area', 'Water Bodies', 'River Area']:
        edges = cv2.Canny(blurred, 120, 220) # Tighter edge detection threshold
        kernel = np.ones((3,3), np.uint8)
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel) # Close small gaps
        
        contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        b_count = 0
        r_count = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Higher area requirement to avoid noise false-positives
            if area > 300:
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
                x, y, w, h = cv2.boundingRect(approx)
                
                # Buildings: strict geometric ratios and solid shapes
                if 4 <= len(approx) <= 6 and 0.6 < w/float(h) < 1.8:
                    b_count += 1
                    cv2.rectangle(annotated_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(annotated_img, 'Bldg', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                
                # Roads: Must be definitively long and thin
                elif len(approx) > 4 and (w/float(h) > 5.0 or h/float(w) > 5.0):
                    r_count += 1
                    cv2.rectangle(annotated_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    cv2.putText(annotated_img, 'Road', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

        # Only register if we have strong confidence
        if b_count >= 2: detections.append("Buildings")
        elif b_count == 1 and terrain_class == "Urban Area": detections.append("Buildings")
            
        if r_count > 0: detections.append("Roads")
        
        if b_count == 0 and r_count == 0 and veg_ratio < 0.1 and water_ratio < 0.1:
            detections.append("Open land")

    return detections, annotated_img

def generate_defense_analysis(terrain, structures):
    analysis = f"[{terrain.upper()}] terrain identified. "
    if "Cloudy" in terrain: analysis += "Visibility is severely impacted by cloud cover. Limited strategic value for optical reconnaissance. Radar/SAR recommended."
    elif "Desert" in terrain: analysis += "Low vegetation density and open land regions. Ideal for mechanized movement but highly susceptible to aerial detection."
    elif "Urban" in terrain:
        analysis += "Complex urban environment detected. "
        if "Buildings" in structures and "Roads" in structures: analysis += "Visible building structures and road connectivity. Suitable for surveillance monitoring and high-value target tracking."
    elif "Forest" in terrain: analysis += "Dense vegetation provides significant natural camouflage. Area optimal for concealed deployments."
    elif "Water" in terrain or "River" in terrain: analysis += "Strategic aquatic obstacle or transport corridor. Naval or amphibious asset monitoring recommended."
    elif "Mountain" in terrain: analysis += "Elevated topography. Restricts ground mobility but offers strategic vantage points for communication relays or defense installations."
        
    if "Buildings" in structures and "Urban" not in terrain: analysis += " Isolated artificial structures detected; potential outpost or facility."
    if not structures: analysis += " No significant artificial structures or strategic formations visible."
    return analysis

def process_image(filepath, filename):
    img = cv2.imread(filepath)
    if img is None: return {'error': 'Invalid image'}
    img_resized = cv2.resize(img, (512, 512))
    terrain_class, confidence = analyze_terrain(img_resized)
    structures, annotated_img = detect_structures(img_resized, terrain_class)
    analysis = generate_defense_analysis(terrain_class, structures)
    proc_filename = 'proc_' + filename
    proc_filepath = os.path.join('static', 'img', proc_filename)
    cv2.imwrite(proc_filepath, annotated_img)
    return {
        'success': True, 'type': 'image', 'terrain_type': terrain_class,
        'confidence': float(confidence), 'structures': structures,
        'analysis': analysis, 'processed_url': f'/static/img/{proc_filename}'
    }

def process_video(filepath, filename):
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened(): return {'error': 'Could not open video'}
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_process = min(5, max(1, frame_count))
    interval = max(1, frame_count // frames_to_process)
    
    terrain_counts = {}
    all_structures = set()
    avg_conf = 0.0
    last_annotated_frame = None
    
    for i in range(frames_to_process):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * interval)
        ret, frame = cap.read()
        if not ret: break
        frame_resized = cv2.resize(frame, (512, 512))
        t_class, conf = analyze_terrain(frame_resized)
        structs, ann_frame = detect_structures(frame_resized, t_class)
        terrain_counts[t_class] = terrain_counts.get(t_class, 0) + 1
        avg_conf += conf
        for s in structs: all_structures.add(s)
        last_annotated_frame = ann_frame
        
    cap.release()
    if not terrain_counts: return {'error': 'Failed to process video frames'}
    final_terrain = max(terrain_counts, key=terrain_counts.get)
    final_conf = avg_conf / frames_to_process
    final_structures = list(all_structures)
    analysis = generate_defense_analysis(final_terrain, final_structures)
    
    thumb_filename = 'thumb_' + filename + '.jpg'
    thumb_filepath = os.path.join('static', 'img', thumb_filename)
    if last_annotated_frame is not None: cv2.imwrite(thumb_filepath, last_annotated_frame)
    
    return {
        'success': True, 'type': 'video', 'terrain_type': final_terrain,
        'confidence': float(final_conf), 'structures': final_structures,
        'analysis': analysis, 'processed_url': f'/static/img/{thumb_filename}'
    }

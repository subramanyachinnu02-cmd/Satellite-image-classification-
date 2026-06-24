import numpy as np
import cv2
import os

# Define the classes
TERRAIN_CLASSES = ['Forest', 'Desert', 'Mountain', 'River', 'Urban Area', 'Agricultural Land']

def load_dummy_model():
    # In a real scenario, we load a pre-trained Keras model:
    # model = tf.keras.models.load_model('model/terrain_classifier.h5')
    # return model
    return None

def predict_terrain(image):
    """
    Mock prediction using image properties to simulate a CNN.
    In actual implementation, use the loaded CNN model.
    """
    # Convert to HSV to check dominant colors for a deterministic "mock" classification
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mean_hsv = cv2.mean(hsv)
    
    hue, sat, val, _ = mean_hsv
    
    # Simple heuristic to make the mock model seem "intelligent" based on color
    if sat < 40 and val > 180:
        idx = 1 # Desert
    elif hue > 35 and hue < 85 and sat > 50:
        idx = 0 # Forest
    elif hue > 90 and hue < 140:
        idx = 3 # River
    elif sat < 60 and val < 150:
        idx = 4 # Urban Area
    elif hue > 20 and hue < 40:
        idx = 5 # Agricultural Land
    else:
        idx = 2 # Mountain
        
    confidence = np.round(np.random.uniform(0.75, 0.98), 2)
    return TERRAIN_CLASSES[idx], confidence

def detect_structures(image):
    """
    Use OpenCV contour detection to find geometric shapes representing structures.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    structures = []
    has_lines = False
    has_rectangles = False
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 100:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            
            if len(approx) == 4:
                has_rectangles = True
            if len(approx) > 4 and area > 500:
                has_lines = True
                
    if has_rectangles:
        structures.append("Buildings")
    if has_lines:
        structures.append("Roads/Runways")
        
    if not structures:
        structures.append("No distinct strategic structures detected")
        
    return structures

def get_defense_analysis(terrain_class, structures):
    """
    Generate defense relevance message based on terrain and structures.
    """
    msg = f"{terrain_class} region detected. "
    
    if terrain_class == 'Urban Area':
        msg += "High density area. "
        if "Buildings" in structures:
            msg += "Area may be useful for surveillance, but poses risks for ground operations due to cover."
    elif terrain_class == 'Forest':
        msg += "Provides natural camouflage. Ideal for concealed troop movements and hidden outposts."
    elif terrain_class == 'Desert':
        msg += "High visibility area. Suitable for armored vehicle movement but vulnerable to aerial reconnaissance."
    elif terrain_class == 'Mountain':
        msg += "Strategic high-ground advantage. Natural defensive barrier, difficult for heavy machinery."
    elif terrain_class == 'River':
        msg += "Natural obstacle. Useful for water supply or requires bridging equipment for crossing."
    elif terrain_class == 'Agricultural Land':
        msg += "Open terrain. Possible landing zones for helicopters or temporary encampments."
        
    if "Roads/Runways" in structures:
        msg += " Detected transport networks indicate high strategic value for logistics and rapid deployment."
        
    return msg

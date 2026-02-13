import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox


def detect_blue_regions(img):
    """Detect blue regions using multiple color spaces"""
    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define multiple blue ranges for different lighting conditions
    blue_ranges = [
        (np.array([100, 50, 50]), np.array([130, 255, 255])),   # Standard blue
        (np.array([90, 40, 40]), np.array([140, 255, 255])),    # Extended blue
        (np.array([105, 60, 60]), np.array([125, 255, 255])),   # Dark blue
    ]
    
    # Create combined mask
    blue_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in blue_ranges:
        mask = cv2.inRange(hsv, lower, upper)
        blue_mask = cv2.bitwise_or(blue_mask, mask)
    
    # Also check LAB color space for better blue detection
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # In LAB, blue is in the negative b channel
    _, b_mask = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Combine HSV and LAB masks
    combined_mask = cv2.bitwise_and(blue_mask, b_mask)
    
    # Apply morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    
    return combined_mask


def find_plate_candidates(img, blue_mask):
    """Find license plate candidates from blue regions"""
    # Find contours in the blue mask
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    img_height, img_width = img.shape[:2]
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by area (license plates are usually not too small or too large)
        min_area = (img_width * img_height) * 0.001  # 0.1% of image
        max_area = (img_width * img_height) * 0.1    # 10% of image
        
        if area < min_area or area > max_area:
            continue
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h
        
        # Chinese license plate aspect ratio is approximately 3.14:1 (440mm/140mm)
        # Allow some tolerance
        if 2.0 < aspect_ratio < 5.0:
            # Check if it's roughly rectangular
            rect_area = w * h
            extent = float(area) / rect_area
            
            if extent > 0.5:  # At least 50% filled
                candidates.append({
                    'contour': contour,
                    'bbox': (x, y, w, h),
                    'area': area,
                    'aspect_ratio': aspect_ratio,
                    'extent': extent
                })
    
    return candidates


def verify_plate_region(img, candidate):
    """Verify if the candidate region contains a valid license plate"""
    x, y, w, h = candidate['bbox']
    
    # Extract region of interest
    roi = img[y:y+h, x:x+w]
    
    if roi.size == 0:
        return False
    
    # Check for white text in the region
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Use adaptive thresholding to find white text
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    
    # Count white pixels
    white_pixels = np.sum(binary == 255)
    total_pixels = binary.size
    white_ratio = white_pixels / total_pixels
    
    # License plates should have some white text (10-60%)
    if 0.1 < white_ratio < 0.6:
        return True
    
    return False


def detect_faces(img):
    """Face detection function"""
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(img, 'Face', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        # Corner markers
        cv2.line(img, (x, y), (x+20, y), (0, 0, 255), 3)
        cv2.line(img, (x, y), (x, y+20), (0, 0, 255), 3)
        cv2.line(img, (x+w, y), (x+w-20, y), (0, 0, 255), 3)
        cv2.line(img, (x+w, y), (x+w, y+20), (0, 0, 255), 3)
        cv2.line(img, (x, y+h), (x+20, y+h), (0, 0, 255), 3)
        cv2.line(img, (x, y+h), (x, y+h-20), (0, 0, 255), 3)
        cv2.line(img, (x+w, y+h), (x+w-20, y+h), (0, 0, 255), 3)
        cv2.line(img, (x+w, y+h), (x+w, y+h-20), (0, 0, 255), 3)
    
    return img, len(faces) > 0


def detect_license_plate(img):
    """License plate detection function with multi-stage approach"""
    # Stage 1: Detect blue regions
    blue_mask = detect_blue_regions(img)
    
    # Stage 2: Find candidates
    candidates = find_plate_candidates(img, blue_mask)
    
    # Stage 3: Verify candidates and draw results
    plate_detected = False
    
    for candidate in candidates:
        if verify_plate_region(img, candidate):
            x, y, w, h = candidate['bbox']
            
            # Draw bounding box
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(img, 'License Plate', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # Corner markers
            cv2.line(img, (x, y), (x+20, y), (0, 255, 0), 3)
            cv2.line(img, (x, y), (x, y+20), (0, 255, 0), 3)
            cv2.line(img, (x+w, y), (x+w-20, y), (0, 255, 0), 3)
            cv2.line(img, (x+w, y), (x+w, y+20), (0, 255, 0), 3)
            cv2.line(img, (x, y+h), (x+20, y+h), (0, 255, 0), 3)
            cv2.line(img, (x, y+h), (x, y+h-20), (0, 255, 0), 3)
            cv2.line(img, (x+w, y+h), (x+w-20, y+h), (0, 255, 0), 3)
            cv2.line(img, (x+w, y+h), (x+w, y+h-20), (0, 255, 0), 3)
            
            plate_detected = True
    
    return img, plate_detected


def process_image(img_path):
    """Image processing function"""
    img = cv2.imread(img_path)
    
    if img is None:
        messagebox.showerror("Error", "Cannot read image")
        return
    
    # Make a copy for detection
    img_copy = img.copy()
    
    # Detect faces
    img_copy, face_detected = detect_faces(img_copy)
    
    # Detect license plates
    img_copy, plate_detected = detect_license_plate(img_copy)
    
    # Check if any target is detected
    if not face_detected and not plate_detected:
        cv2.destroyAllWindows()
        messagebox.showerror("Error", "No faces or license plates detected")
        return
    
    # Display results
    cv2.imshow('License Plate & Face Detection', img_copy)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def select_file():
    """File selection function"""
    file_path = filedialog.askopenfilename(
        title="Select Image File",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.gif"), ("All Files", "*.*")]
    )
    
    if file_path:
        process_image(file_path)


def main():
    """Main function - Create GUI window"""
    root = tk.Tk()
    root.title("License Plate & Face Recognition System")
    root.geometry("400x200")
    root.resizable(False, False)
    
    # Center the window
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f"{width}x{height}+{x}+{y}")
    
    # Create title label
    title_label = tk.Label(root, text="License Plate & Face Recognition", font=("Arial", 16, "bold"))
    title_label.pack(pady=20)
    
    # Create select file button
    select_button = tk.Button(
        root, 
        text="Select Image File", 
        command=select_file, 
        font=("Arial", 12),
        width=20, 
        height=2
    )
    select_button.pack(pady=10)
    
    # Create info label
    info_label = tk.Label(root, text="Supported formats: JPG, JPEG, PNG, BMP, GIF", font=("Arial", 10))
    info_label.pack(pady=10)
    
    # Run main loop
    root.mainloop()


if __name__ == "__main__":
    main()

import cv2
import numpy as np
from PIL import Image

def get_skew_angle(cv_img) -> float:
    # Convert to grayscale if not already
    if len(cv_img.shape) == 3:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv_img.copy()
        
    # Apply thresholding
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    # Dilate to connect text lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 5))
    dilate = cv2.dilate(thresh, kernel, iterations=2)
    
    # Find all contours
    contours, _ = cv2.findContours(dilate, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    angles = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 100: # Filter small noise
            continue
            
        rect = cv2.minAreaRect(contour)
        angle = rect[-1]
        
        # Adjust angle formatting (OpenCV returns angle in range [-90, 0] or [0, 90] depending on version)
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = 90 - angle
            
        angles.append(angle)
        
    if not angles:
        return 0.0
        
    # Return median angle to filter outliers
    return float(np.median(angles))

def rotate_image(cv_img, angle: float):
    if abs(angle) < 0.5: # Don't rotate if rotation is negligible
        return cv_img.copy()
        
    (h, w) = cv_img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Calculate the bounding box size of the rotated image to avoid cropping
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    
    # Adjust rotation matrix to account for translation
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    
    # Perform rotation with off-white background
    rotated = cv2.warpAffine(cv_img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 245, 245))
    return rotated

def preprocess_image_for_ocr(image_path_or_pil):
    # Load image
    if isinstance(image_path_or_pil, str):
        cv_img = cv2.imread(image_path_or_pil)
    elif isinstance(image_path_or_pil, Image.Image):
        # Convert PIL to CV image (RGB to BGR)
        cv_img = cv2.cvtColor(np.array(image_path_or_pil), cv2.COLOR_RGB2BGR)
    else:
        cv_img = image_path_or_pil.copy()
        
    if cv_img is None:
        raise ValueError("Invalid image input for preprocessing")
        
    # Detect skew and rotate
    angle = get_skew_angle(cv_img)
    deskewed = rotate_image(cv_img, angle)
    
    # Standard thresholding & denoising for better OCR accuracy
    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    
    # Adaptive thresholding
    binarized = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # Return both preprocessed image and original colored rotated image for preview
    # Standard return format: PIL image
    deskewed_rgb = cv2.cvtColor(deskewed, cv2.COLOR_BGR2RGB)
    binarized_pil = Image.fromarray(binarized)
    deskewed_pil = Image.fromarray(deskewed_rgb)
    
    return {
        "binarized": binarized_pil,
        "deskewed": deskewed_pil,
        "angle": angle
    }

if __name__ == "__main__":
    print("OCR Preprocessor functions defined successfully.")

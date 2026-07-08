import os
import pytesseract
from PIL import Image

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from ocr.preprocessor import preprocess_image_for_ocr

# Configure pytesseract path if config has it and path exists
if hasattr(config, "TESSERACT_CMD") and os.path.exists(config.TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

class OCREngine:
    def __init__(self):
        # We can check if tesseract is installed by running a simple test
        try:
            _ = pytesseract.get_tesseract_version()
            self.tesseract_available = True
            print("Tesseract OCR is available.")
        except Exception as e:
            self.tesseract_available = False
            print("Warning: Tesseract OCR is NOT found or configured correctly on your system.")
            print("Please make sure Tesseract is installed and path is configured in config.py.")
            print(f"Error: {e}")

    def run_ocr_on_image(self, img_path_or_pil):
        # Apply preprocessing (deskewing and binarization)
        prep_results = preprocess_image_for_ocr(img_path_or_pil)
        binarized_img = prep_results["binarized"]
        deskewed_img = prep_results["deskewed"]
        angle = prep_results["angle"]
        
        if not self.tesseract_available:
            raise RuntimeError("Tesseract OCR is not installed or configured correctly.")
            
        # Run OCR
        # We use standard page segmentation mode 3 (Fully automatic page segmentation, but no OSD)
        custom_config = r'--psm 3'
        
        # We can run OCR on either binarized or deskewed (sometimes colored deskewed works better, let's try deskewed first and fall back to binarized if needed)
        text = pytesseract.image_to_string(deskewed_img, config=custom_config)
        
        # If OCR fails or is empty, try on binarized
        if not text.strip():
            text = pytesseract.image_to_string(binarized_img, config=custom_config)
        
        
        

        return {
            "text": text,
            "skew_angle": angle,
            "preprocessed_image": deskewed_img
        }

    def process_document(self, doc_path):
        if not os.path.exists(doc_path):
            raise FileNotFoundError(f"Document file not found: {doc_path}")
            
        ext = os.path.splitext(doc_path)[1].lower()
        
        if ext in [".pdf"]:
            # PDF Multi-page processing
            try:
                from pdf2image import convert_from_path
                pages = convert_from_path(doc_path)
            except Exception as e:
                raise ImportError(
                    f"Failed to process PDF. Ensure 'pdf2image' is installed and 'poppler' is in path.\nDetail: {e}"
                )
                
            full_text_list = []
            angles = []
            for i, page in enumerate(pages):
                print(f"Running OCR on page {i+1}/{len(pages)}...")
                res = self.run_ocr_on_image(page)
                full_text_list.append(f"--- PAGE {i+1} ---\n{res['text']}")
                angles.append(res["skew_angle"])
                
            return {
                "text": "\n\n".join(full_text_list),
                "skew_angles": angles,
                "pages_count": len(pages)
            }
        elif ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
            # Single image processing
            res = self.run_ocr_on_image(doc_path)
            return {
                "text": res["text"],
                "skew_angles": [res["skew_angle"]],
                "pages_count": 1
            }
        else:
            raise ValueError(f"Unsupported file format: {ext}")

if __name__ == "__main__":
    engine = OCREngine()
    print("OCR Engine initialized.")

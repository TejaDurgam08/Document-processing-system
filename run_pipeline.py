import os
import json
import argparse
from PIL import Image

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from classifier.inference import DocumentClassifier
from ocr.engine import OCREngine
from extractor.inference import LayoutLMEntityExtractor

class IDPPipeline:
    def __init__(self):
        print("Initializing Intelligent Document Processing Pipeline with LayoutLM...")
        self.classifier = DocumentClassifier()
        self.ocr_engine = OCREngine()
        self.extractor = LayoutLMEntityExtractor()
        print("Pipeline components loaded successfully!\n" + "="*50)

    def process(self, file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Target file not found: {file_path}")
            
        ext = os.path.splitext(file_path)[1].lower()
        
        # 1. Classification
        classification_img = None
        if ext == ".pdf":
            try:
                from pdf2image import convert_from_path
                pages = convert_from_path(file_path, first_page=1, last_page=1)
                if pages:
                    classification_img = pages[0]
            except Exception as e:
                print(f"Warning: Could not extract first page for classification. Fallback to image-loader: {e}")
        else:
            try:
                classification_img = Image.open(file_path)
            except Exception as e:
                print(f"Error loading image: {e}")
                
        # Run classification
        if classification_img:
            class_res = self.classifier.predict(classification_img)
        else:
            class_res = {
                "document_type": "UNKNOWN",
                "confidence": 0.0
            }
            
        print(f"Classified Document as: {class_res['document_type']} (Confidence: {class_res['confidence']})")
        
           

        print("---------Running OCR Pipeline... -----------")
        ocr_res = self.ocr_engine.process_document(file_path)
        extracted_text = ocr_res["text"]

        print(f"Extracted Text:\n{extracted_text}\n")


        print("---------LayoutLM Entity Extraction... -----------")
        img_to_extract = classification_img
        if img_to_extract is None:
            try:
                img_to_extract = Image.open(file_path)
            except Exception as e:
                print(f"Error loading image for extraction: {e}")
                
        entities = {}
        if img_to_extract:
            entities = self.extractor.extract_entities(img_to_extract)
        else:
            print("Warning: Could not load image for LayoutLM entity extraction.")
        
        # 3. Compile final output structure
        final_output = {
            "document_classification": class_res,
            "extracted_entities": entities
        }
        
        return final_output

if __name__ == "__main__":
    print(f"Starting IDP Pipeline ")
    parser = argparse.ArgumentParser(description="Intelligent Document Processing Pipeline CLI")
    parser.add_argument("file_path", type=str, help="Path to the document image or PDF file to process")
    parser.add_argument("--output", type=str, default=None, help="Path to save the JSON output results")
    args = parser.parse_args()
    
   
    try:
        pipeline = IDPPipeline()
        results = pipeline.process(args.file_path)
        
        formatted_json = json.dumps(results, indent=2, ensure_ascii=False)
        print("\n--- PROCESSING RESULTS ---")
        print(formatted_json)
        print("-" * 26)
        
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(formatted_json)
            print(f"Results successfully saved to {args.output}")
            
    except Exception as e:
        print(f"\nPipeline processing failed: {e}")
        import traceback
        traceback.print_exc()

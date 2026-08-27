"""
Local Preprocessing Script: RSNA Pneumonia Detection Challenge
Purpose: Conserve Google Colab I/O and memory by performing extraction, 
resizing (224x224), and converting DICOM format to JPG locally, 
then compressing it into a ZIP file (rsna_preprocessed.zip).
"""

import os
import cv2
import pydicom
import zipfile
import numpy as np
from tqdm import tqdm

# 1. Path Configuration (Using Relative Paths)
RAW_DICOM_DIR = r'./rsna_raw_data/stage_2_train_images' 
OUTPUT_DIR = r'./rsna_preprocessed_224'
ZIP_FILENAME = r'./rsna_preprocessed.zip'
TARGET_SIZE = (224, 224)

def preprocess_and_zip():
    # Create output folder if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    dicom_files = [f for f in os.listdir(RAW_DICOM_DIR) if f.endswith('.dcm')]
    print(f"Total images found: {len(dicom_files)}")
    
    # 2. Conversion and Resizing Process
    for filename in tqdm(dicom_files, desc="Processing DICOM to JPG"):
        filepath = os.path.join(RAW_DICOM_DIR, filename)
        
        # Read DICOM medical file
        dicom = pydicom.dcmread(filepath)
        img = dicom.pixel_array
        
        # Normalize to 0-255 scale (Grayscale)
        img = img - np.min(img)
        img = (img / np.max(img) * 255).astype(np.uint8)
        
        # Resize to 224x224
        img_resized = cv2.resize(img, TARGET_SIZE)
        
        # Save as JPG
        jpg_filename = filename.replace('.dcm', '.jpg')
        cv2.imwrite(os.path.join(OUTPUT_DIR, jpg_filename), img_resized)
        
    # 3. ZIP Compression (For uploading to Google Drive)
    print(f"\nCompressing folder {OUTPUT_DIR} into {ZIP_FILENAME}...")
    with zipfile.ZipFile(ZIP_FILENAME, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(OUTPUT_DIR):
            for file in tqdm(files, desc="Zipping files"):
                zipf.write(os.path.join(root, file), arcname=file)
                
    print("\n✅ Preprocessing complete! Please upload 'rsna_preprocessed.zip' to your Google Drive.")

if __name__ == '__main__':
    preprocess_and_zip()
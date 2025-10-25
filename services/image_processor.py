
import cv2
import numpy as np
import base64
import torch
from io import BytesIO
from PIL import Image
from typing import Tuple
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import Config


class ImageProcessor:
    """Handles image processing operations for crack detection"""
    
    def __init__(self):
        self.transform = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406),
                       std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    
    def base64_to_image(self, base64_string: str) -> np.ndarray:
        """Convert base64 string to numpy array"""
        img_data = base64.b64decode(base64_string)
        img = Image.open(BytesIO(img_data))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    
    def process_uploaded_image(self, file_content: bytes) -> np.ndarray:
        """Process uploaded image file"""
        try:
            # Read image from bytes
            img = Image.open(BytesIO(file_content))
            img_array = np.array(img)
            
            # Convert to RGB if needed
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                img_rgb = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_rgb = img_array
                
            return img_rgb
        except Exception as e:
            raise ValueError(f"Error processing image: {str(e)}")
    
    def preprocess_patch(self, patch: np.ndarray) -> torch.Tensor:
        """Preprocess image patch for model inference"""
        return self.transform(image=patch)["image"]
    
    def extract_walls_from_image(self, image: np.ndarray, target_size: Tuple[int, int] = (200, 150)) -> np.ndarray:
        """Extract wall/structure edges from original image"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Resize to fit in building section
            resized = cv2.resize(gray, target_size)
            
            # Edge detection to find walls/structures
            edges = cv2.Canny(resized, 50, 150, apertureSize=3)
            
            # Morphological operations to clean up edges
            kernel = np.ones((2, 2), np.uint8)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            
            return edges
        except Exception as e:
            print(f"Error in extract_walls_from_image: {e}")
            # Return empty edges if error occurs
            return np.zeros(target_size[::-1], dtype=np.uint8)
    
    def create_overlay_image(self, original: np.ndarray, mask: np.ndarray, alpha: float = 0.3) -> np.ndarray:
        """Create overlay image with crack detection results"""
        # Convert mask to 3-channel
        mask_colored = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
        
        # Blend original and mask
        overlay = cv2.addWeighted(original, 1 - alpha, mask_colored, alpha, 0)
        
        return overlay

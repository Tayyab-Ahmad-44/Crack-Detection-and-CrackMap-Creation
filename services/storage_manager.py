
import os
import json
import uuid
import cv2
import numpy as np
from datetime import datetime
from typing import Dict, Optional, Tuple
from config import Config


class StorageManager:
    """Manages image storage and metadata"""
    
    def __init__(self):
        self.storage_dir = Config.STORAGE_DIR
        self.metadata_file = Config.METADATA_FILE
        self._ensure_storage_directory()
    
    def _ensure_storage_directory(self) -> None:
        """Create storage directory if it doesn't exist"""
        os.makedirs(self.storage_dir, exist_ok=True)
    
    def load_metadata(self) -> Dict:
        """Load image metadata from file"""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading metadata: {e}")
                return {}
        return {}
    
    def save_metadata(self, metadata: Dict) -> None:
        """Save image metadata to file"""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
        except Exception as e:
            print(f"Error saving metadata: {e}")
    
    def store_image(self, image_array: np.ndarray, image_type: str = "overlay", 
                   original_filename: Optional[str] = None) -> Tuple[str, str]:
        """Store image and return unique ID and path"""
        # Generate unique ID
        image_id = str(uuid.uuid4())
        
        # Create filename with ID and type
        file_extension = ".jpg"
        filename = f"{image_id}_{image_type}{file_extension}"
        file_path = os.path.join(self.storage_dir, filename)
        
        # Save image
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        cv2.imwrite(file_path, image_array, encode_param)
        
        # Update metadata
        metadata = self.load_metadata()
        metadata[image_id] = {
            "filename": filename,
            "file_path": file_path,
            "image_type": image_type,
            "original_filename": original_filename,
            "created_at": datetime.now().isoformat(),
            "file_size": os.path.getsize(file_path)
        }
        self.save_metadata(metadata)
        
        return image_id, file_path
    
    def get_image_info(self, image_id: str) -> Optional[Dict]:
        """Get image information by ID"""
        metadata = self.load_metadata()
        return metadata.get(image_id)
    
    def get_image_path(self, image_id: str) -> Optional[str]:
        """Get image file path by ID"""
        image_info = self.get_image_info(image_id)
        if image_info:
            return image_info.get("file_path")
        return None
    
    def delete_image(self, image_id: str) -> bool:
        """Delete image and its metadata"""
        try:
            image_info = self.get_image_info(image_id)
            if image_info:
                # Delete file
                file_path = image_info.get("file_path")
                if file_path and os.path.exists(file_path):
                    os.remove(file_path)
                
                # Remove from metadata
                metadata = self.load_metadata()
                if image_id in metadata:
                    del metadata[image_id]
                    self.save_metadata(metadata)
                
                return True
            return False
        except Exception as e:
            print(f"Error deleting image {image_id}: {e}")
            return False
    
    def list_images(self, image_type: Optional[str] = None) -> Dict:
        """List all stored images, optionally filtered by type"""
        metadata = self.load_metadata()
        
        if image_type:
            return {k: v for k, v in metadata.items() if v.get("image_type") == image_type}
        
        return metadata

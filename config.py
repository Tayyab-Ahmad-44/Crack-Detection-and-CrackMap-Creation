
import os
import torch
from typing import Optional


class Config:
    """Application configuration class"""
    
    # Model Configuration
    MODEL_PATH: str = ""
    PATCH_SIZE: int = 512
    STRIDE: int = 384
    DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_AMP: bool = True
    PIXEL_TO_MM: float = 0.2 
    
    
    # Storage Configuration
    STORAGE_DIR: str = "stored_images"
    METADATA_FILE: str = "image_metadata.json"
    
    # API Configuration
    API_TITLE: str = "Crack Detection API"
    API_DESCRIPTION: str = "API for crack detection and analysis"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    
    # Ngrok Configuration (optional)
    NGROK_AUTH_TOKEN: Optional[str] = ""
    USE_NGROK: bool = True
    
    
    @classmethod
    def create_storage_directory(cls) -> None:
        """Create storage directory if it doesn't exist"""
        os.makedirs(cls.STORAGE_DIR, exist_ok=True)
    
    
    @classmethod
    def get_model_path(cls) -> str:
        """Get the model path, with fallback to current directory"""
        if os.path.exists(cls.MODEL_PATH):
            return cls.MODEL_PATH
        
        # Fallback to current directory
        fallback_path = os.path.join(os.getcwd(), "resnet50.pth")
        if os.path.exists(fallback_path):
            return fallback_path
        
        return cls.MODEL_PATH

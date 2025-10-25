"""
Model management for crack detection
"""
import os
import torch
import segmentation_models_pytorch as smp
from typing import Optional
from config import Config


class ModelManager:
    """Manages the crack detection model"""
    
    def __init__(self):
        self.model: Optional[torch.nn.Module] = None
        self.model_loaded: bool = False
        self._load_model()
    
    def _load_model(self) -> bool:
        """Load the model if it exists"""
        model_path = Config.get_model_path()
        
        if os.path.exists(model_path):
            try:
                self.model = smp.Unet(
                    encoder_name="resnet50",
                    encoder_weights=None,
                    in_channels=3,
                    classes=1
                )
                self.model.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
                self.model = self.model.to(Config.DEVICE)
                self.model.eval()
                self.model_loaded = True
                print(f"Model loaded successfully from {model_path}")
                return True
            except Exception as e:
                print(f"Error loading model: {e}")
                self.model_loaded = False
                return False
        else:
            print(f"Model file not found at {model_path}")
            self.model_loaded = False
            return False
    
    def get_model(self) -> Optional[torch.nn.Module]:
        """Get the loaded model"""
        return self.model
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded"""
        return self.model_loaded
    
    def reload_model(self) -> bool:
        """Reload the model"""
        self.model = None
        self.model_loaded = False
        return self._load_model()

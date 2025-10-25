
import base64
import cv2
from io import BytesIO
from typing import List
from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from fastapi.responses import FileResponse
from PIL import Image
import numpy as np

from models.model_manager import ModelManager
from services.image_processor import ImageProcessor
from services.storage_manager import StorageManager
from services.crack_detector import CrackDetector


# Create router
router = APIRouter()

# Initialize services (these would typically be injected via dependency injection)
model_manager = ModelManager()
image_processor = ImageProcessor()
storage_manager = StorageManager()
crack_detector = CrackDetector(model_manager, image_processor)


@router.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Crack Detection API is running",
        "model_loaded": model_manager.is_model_loaded()
    }


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model_manager.is_model_loaded()
    }


@router.post("/detect-single")
async def detect_single_image(file: UploadFile = File(...)):
    """Detect cracks in a single image"""
    if not model_manager.is_model_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Process uploaded image
        file_content = await file.read()
        image = image_processor.process_uploaded_image(file_content)
        
        # Detect cracks
        mask, results = crack_detector.detect_cracks(image)
        
        # Create overlay image
        overlay_image = image.copy()
        overlay_image, _ = crack_detector.classify_and_overlay(overlay_image, mask)
        
        # Store images
        overlay_id, overlay_path = storage_manager.store_image(
            overlay_image, "overlay", file.filename)
        
        # Convert overlay to base64 for response
        _, buffer = cv2.imencode('.jpg', overlay_image)
        overlay_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            "status": "success",
            "cracks_detected": len(results),
            "filename": file.filename,
            "overlay_image": overlay_base64,
            "overlay_id": overlay_id
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/detect-batch")
async def detect_batch_images(files: List[UploadFile] = File(...)):
    """Detect cracks in multiple images"""
    if not model_manager.is_model_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Too many files. Maximum 10 files allowed.")
    
    try:
        results = []
        images_group = []
        cracks_group = []
        
        # Process each image
        for file in files:
            file_content = await file.read()
            image = image_processor.process_uploaded_image(file_content)
            images_group.append(image)
            
            # Detect cracks
            mask, crack_results = crack_detector.detect_cracks(image)
            cracks_group.append(crack_results)
            
            # Store overlay
            overlay_image = image.copy()
            overlay_image, _ = crack_detector.classify_and_overlay(overlay_image, mask)
            overlay_id, _ = storage_manager.store_image(
                overlay_image, "overlay", file.filename)
            
            results.append({
                "filename": file.filename,
                "cracks_detected": len(crack_results),
                "overlay_id": overlay_id
            })
        
        # Create crack map
        map_id = f"batch_{len(files)}"
        crack_map_canvas = crack_detector.create_architectural_crack_map(
            cracks_group, images_group, map_id)
        
        # Store crack map
        crack_map_id, _ = storage_manager.store_image(
            crack_map_canvas, "crack_map", f"crack_map_{map_id}")
        
        return {
            "status": "success",
            "total_images": len(files),
            "results": results,
            "crack_map_id": crack_map_id
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/image/{image_id}")
async def get_image(image_id: str):
    """Get stored image by ID"""
    image_path = storage_manager.get_image_path(image_id)
    if not image_path:
        raise HTTPException(status_code=404, detail="Image not found")
    
    return FileResponse(image_path)


@router.get("/image/{image_id}/info")
async def get_image_info(image_id: str):
    """Get image information by ID"""
    image_info = storage_manager.get_image_info(image_id)
    if not image_info:
        raise HTTPException(status_code=404, detail="Image not found")
    
    return image_info



@router.delete("/image/{image_id}")
async def delete_image(image_id: str):
    """Delete image by ID"""
    success = storage_manager.delete_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="Image not found")
    
    return {"status": "success", "message": f"Image {image_id} deleted"}



@router.get("/images")
async def list_images(image_type: str = None):
    """List all stored images"""
    images = storage_manager.list_images(image_type)
    return {"images": images, "count": len(images)}



@router.post("/reload-model")
async def reload_model():
    """Reload the model"""
    success = model_manager.reload_model()
    if success:
        return {"status": "success", "message": "Model reloaded successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to reload model")

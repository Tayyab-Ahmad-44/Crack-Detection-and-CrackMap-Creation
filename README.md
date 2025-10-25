# Crack Detection API

A modular FastAPI application for crack detection and analysis in images using deep learning.

## Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules for configuration, models, services, and API routes
- **Crack Detection**: Uses a finetuned U-Net model with ResNet50 encoder for crack segmentation
- **Crack Classification**: Classifies cracks by width (C1-C4) and length (L1-L4)
- **Image Storage**: Images are stored with unique IDs and can be accessed via dedicated endpoints
- **Overlay Images**: Returns images with detected cracks highlighted and labeled
- **Architectural Crack Maps**: Generates comprehensive crack maps for multiple images
- **Batch Processing**: Process multiple images at once (up to 10 images)
- **Image Management**: List, retrieve, and delete stored images

## Project Structure

```
backend/
├── api/                    # API routes and endpoints
│   ├── __init__.py
│   └── routes.py
├── models/                 # Model management
│   ├── __init__.py
│   └── model_manager.py
├── services/              # Business logic services
│   ├── __init__.py
│   ├── image_processor.py
│   ├── storage_manager.py
│   └── crack_detector.py
├── config.py              # Configuration settings
├── main.py                # Application entry point
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Place your trained model file (`resnet50.pth`) in the project directory

3. Run the application:
```bash
python main.py
```

The API will be available at `http://localhost:8000`

## API Endpoints

### 1. Root Endpoint
- **GET** `/`
- Returns basic API information and model status

### 2. Health Check
- **GET** `/health`
- Returns API health status

### 3. Single Image Detection
- **POST** `/detect-single`
- Upload a single image for crack detection
- **Input**: Image file (jpg, png, jpeg)
- **Output**: 
  - Number of cracks detected
  - Overlay image ID (for accessing the processed image)
  - Base64 encoded overlay image (for immediate use)

### 4. Batch Image Detection
- **POST** `/detect-batch`
- Upload multiple images for batch crack detection (max 10 images)
- **Input**: Multiple image files
- **Output**:
  - Results for each image with overlay IDs
  - Crack map ID for the combined architectural view

### 5. Image Management
- **GET** `/image/{image_id}` - Retrieve stored image by ID
- **GET** `/image/{image_id}/info` - Get image metadata
- **DELETE** `/image/{image_id}` - Delete stored image
- **GET** `/images` - List all stored images (with optional type filter)

### 6. Model Management
- **POST** `/reload-model` - Reload the detection model

## Usage Examples

### Using curl for single image:

```bash
curl -X POST "http://localhost:8000/detect-single" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_image.jpg"
```

### Using curl for batch images:

```bash
curl -X POST "http://localhost:8000/detect-batch" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "files=@image1.jpg" \
     -F "files=@image2.jpg" \
     -F "files=@image3.jpg"
```

### Accessing stored images:

```bash
# Get image by ID
curl -X GET "http://localhost:8000/image/{image_id}"

# Get image metadata
curl -X GET "http://localhost:8000/image/{image_id}/info"

# List all images
curl -X GET "http://localhost:8000/images"
```

### Using Python requests:

```python
import requests

# Single image detection
with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/detect-single',
        files={'file': f}
    )
    result = response.json()
    print(f"Cracks detected: {result['cracks_detected']}")
    print(f"Overlay ID: {result['overlay_id']}")

# Batch image detection
files = [('files', open('image1.jpg', 'rb')), 
         ('files', open('image2.jpg', 'rb'))]
response = requests.post(
    'http://localhost:8000/detect-batch',
    files=files
)
result = response.json()
print(f"Total images processed: {result['total_images']}")
print(f"Crack map ID: {result['crack_map_id']}")

# Access stored image
image_response = requests.get(f"http://localhost:8000/image/{result['overlay_id']}")
with open('downloaded_overlay.jpg', 'wb') as f:
    f.write(image_response.content)
```

## Response Format

### Single Image Response:
```json
{
  "status": "success",
  "cracks_detected": 3,
  "filename": "image.jpg",
  "overlay_image": "base64_encoded_image",
  "overlay_id": "uuid-string-for-image-access"
}
```

### Batch Images Response:
```json
{
  "status": "success",
  "total_images": 3,
  "results": [
    {
      "filename": "image1.jpg",
      "cracks_detected": 2,
      "overlay_id": "uuid-string-for-image1"
    },
    {
      "filename": "image2.jpg", 
      "cracks_detected": 1,
      "overlay_id": "uuid-string-for-image2"
    }
  ],
  "crack_map_id": "uuid-string-for-crack-map"
}
```

### Image Metadata Response:
```json
{
  "filename": "uuid_overlay.jpg",
  "file_path": "/path/to/stored/image.jpg",
  "image_type": "overlay",
  "original_filename": "input_image.jpg",
  "created_at": "2024-01-01T12:00:00.000000",
  "file_size": 123456
}
```

## Crack Classification

- **Width Classification**:
  - C1: Width < 0.1mm
  - C2: Width < 1mm
  - C3: Width < 5mm
  - C4: Width ≥ 5mm

- **Length Classification**:
  - L1: Length < 1000mm
  - L2: Length < 2000mm
  - L3: Length < 3000mm
  - L4: Length ≥ 3000mm

## Configuration

The application uses a centralized configuration system in `config.py`. Key settings include:

- **Model Configuration**: Model path, patch size, stride, device settings
- **Storage Configuration**: Storage directory and metadata file paths
- **API Configuration**: Host, port, and API metadata
- **Ngrok Configuration**: Optional tunnel setup for external access

## Image Storage System

- **Unique IDs**: Each processed image gets a unique UUID for identification
- **Metadata Tracking**: Images are stored with metadata including creation time, file size, and original filename
- **Type Classification**: Images are categorized by type (overlay, crack_map, etc.)
- **Access Control**: Images can be retrieved, listed, and deleted via API endpoints

## API Documentation

Once the server is running, visit `http://localhost:8000/docs` for interactive API documentation.

## Modular Architecture Benefits

- **Separation of Concerns**: Each module has a single responsibility
- **Easy Testing**: Individual components can be tested independently
- **Maintainability**: Changes to one module don't affect others
- **Scalability**: Easy to add new features or modify existing ones
- **Configuration Management**: Centralized settings that are easy to modify
- **Error Handling**: Proper exception handling throughout the application

## Notes

- The model file path is configurable in `config.py`
- Images are processed using sliding window inference for better accuracy
- Processed images are stored with unique IDs and can be accessed via dedicated endpoints
- The API supports common image formats (JPG, PNG, JPEG)
- Maximum batch size is limited to 10 images for performance reasons
- All images are stored in the `stored_images` directory with metadata tracking



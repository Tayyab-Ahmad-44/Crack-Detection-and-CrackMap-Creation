
import cv2
import numpy as np
import torch
from typing import List, Tuple, Optional
from config import Config
from models.model_manager import ModelManager
from services.image_processor import ImageProcessor


class CrackDetector:
    """Handles crack detection using sliding window inference"""
    
    def __init__(self, model_manager: ModelManager, image_processor: ImageProcessor):
        self.model_manager = model_manager
        self.image_processor = image_processor
        self.model = model_manager.get_model()
    
    def sliding_window_inference(self, image: np.ndarray, patch_size: int = None, 
                               stride: int = None, batch_size: int = 4) -> np.ndarray:
        """Perform sliding window inference on the image"""
        if self.model is None:
            raise ValueError("Model not loaded")
        
        patch_size = patch_size or Config.PATCH_SIZE
        stride = stride or Config.STRIDE
        
        H, W, _ = image.shape
        ph, pw = patch_size, patch_size

        # pad image to fit
        pad_h = (np.ceil((H - ph) / stride) * stride + ph - H).astype(int) if H > ph else ph - H
        pad_w = (np.ceil((W - pw) / stride) * stride + pw - W).astype(int) if W > pw else pw - W
        img_padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w,
                                        cv2.BORDER_CONSTANT, value=0)
        Hp, Wp, _ = img_padded.shape

        coords, patches = [], []
        for y in range(0, Hp - ph + 1, stride):
            for x in range(0, Wp - pw + 1, stride):
                patch = img_padded[y:y+ph, x:x+pw]
                patches.append(patch)
                coords.append((y, x))

        probs = []
        with torch.no_grad():
            for i in range(0, len(patches), batch_size):
                batch = patches[i:i+batch_size]
                batch_t = [self.image_processor.preprocess_patch(p) for p in batch]
                batch_t = torch.stack(batch_t).to(Config.DEVICE)

                if Config.USE_AMP:
                    with torch.amp.autocast(device_type=Config.DEVICE.type):
                        out = self.model(batch_t)
                else:
                    out = self.model(batch_t)

                out_prob = torch.sigmoid(out).cpu().numpy()
                probs.extend([p[0] for p in out_prob])

        # stitch
        prob_canvas = np.zeros((Hp, Wp), dtype=np.float32)
        count_canvas = np.zeros((Hp, Wp), dtype=np.float32)

        for (y, x), p in zip(coords, probs):
            prob_canvas[y:y+ph, x:x+pw] += p
            count_canvas[y:y+ph, x:x+pw] += 1.0

        prob_canvas /= np.maximum(count_canvas, 1e-8)
        return prob_canvas[:H, :W]
    
    def classify_and_overlay(self, image: np.ndarray, mask: np.ndarray, 
                           crack_id: str = "crack") -> Tuple[np.ndarray, List[Tuple]]:
        """Classify cracks and create overlay image"""
        results = []
        try:
            # Convert mask to binary
            binary_mask = (mask > 0.5).astype(np.uint8) * 255
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                if cv2.contourArea(cnt) < 50:  # skip tiny noise
                    continue

                # bounding box
                x, y, w, h = cv2.boundingRect(cnt)
                crack_width_mm = max(1, int(w * Config.PIXEL_TO_MM - 0.2))  # deduct margin
                crack_length_mm = int(cv2.arcLength(cnt, False) * Config.PIXEL_TO_MM)

                # classify width
                if crack_width_mm < 0.1:
                    c_class = "C1"
                elif crack_width_mm < 1:
                    c_class = "C2"
                elif crack_width_mm < 5:
                    c_class = "C3"
                else:
                    c_class = "C4"

                # classify length (L1, L2, L3..)
                if crack_length_mm < 1000:
                    l_class = "L1"
                elif crack_length_mm < 2000:
                    l_class = "L2"
                elif crack_length_mm < 3000:
                    l_class = "L3"
                else:
                    l_class = "L4"

                label = f"{c_class}{l_class}"
                cx, cy = x + w // 2, y + h // 2

                cv2.putText(image, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (255, 0, 0), 3, cv2.LINE_AA)

                results.append((cnt, label))
        except Exception as e:
            print(f"Error in classify_and_overlay: {e}")
            
        return image, results
    
    def detect_cracks(self, image: np.ndarray) -> Tuple[np.ndarray, List[Tuple]]:
        """Detect cracks in an image and return mask and results"""
        if not self.model_manager.is_model_loaded():
            raise ValueError("Model not loaded")
        
        # Perform inference
        mask = self.sliding_window_inference(image)
        
        # Create overlay and classify
        overlay_image = image.copy()
        overlay_image, results = self.classify_and_overlay(overlay_image, mask)
        
        return mask, results
    
    def create_architectural_crack_map(self, cracks_group: List[List[Tuple]], 
                                     images_group: List[np.ndarray], 
                                     map_id: str) -> str:
        """Create architectural-style crack map with building layouts"""
        try:
            print("Starting crack map creation...")
            
            # Create smaller canvas for faster processing
            canvas = np.ones((800, 1200, 3), dtype=np.uint8) * 255
            
            # Define smaller building section positions
            sections = [
                (50, 50, 350, 250),      # Top-left
                (450, 50, 350, 250),     # Top-center  
                (850, 50, 300, 250),     # Top-right
                (50, 350, 350, 250),     # Bottom-left
                (450, 350, 350, 250),    # Bottom-center
                (850, 350, 300, 250)     # Bottom-right
            ]
            
            # Add simplified title
            cv2.putText(canvas, "CRACK DETECTION MAP", (400, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
            
            print("Processing sections...")
            
            for i, (cracks, original_img) in enumerate(zip(cracks_group, images_group)):
                if i >= 6:  # Only process first 6 images
                    break
                
                print(f"Processing section {i+1}")
                x, y, w, h = sections[i]
                
                # Draw section border
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 0), 2)
                
                # Add section number
                cv2.putText(canvas, f"SEC {i+1}", (x + 10, y + 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                # Simplified wall extraction - skip if None
                if original_img is not None:
                    try:
                        # Smaller wall area for faster processing
                        wall_height = min(h - 40, 180)
                        wall_width = min(w - 30, 280)
                        
                        wall_edges = self.image_processor.extract_walls_from_image(
                            original_img, (wall_width, wall_height))
                        
                        # Simplified wall rendering
                        wall_mask = wall_edges > 0
                        canvas_y_start = y + 30
                        canvas_x_start = x + 15
                        
                        # Ensure bounds
                        canvas_y_end = min(canvas_y_start + wall_height, canvas.shape[0])
                        canvas_x_end = min(canvas_x_start + wall_width, canvas.shape[1])
                        
                        # Draw walls directly on canvas
                        for wy in range(wall_height):
                            for wx in range(wall_width):
                                if (canvas_y_start + wy < canvas.shape[0] and 
                                    canvas_x_start + wx < canvas.shape[1] and
                                    wy < wall_mask.shape[0] and wx < wall_mask.shape[1]):
                                    if wall_mask[wy, wx]:
                                        canvas[canvas_y_start + wy, canvas_x_start + wx] = [100, 100, 100]
                    except Exception as e:
                        print(f"Error processing walls for section {i+1}: {e}")
                
                # Simplified crack rendering
                try:
                    for cnt, label in cracks:
                        if len(cnt) > 2:  # Minimum points for a contour
                            # Get bounding rect for scaling
                            rect = cv2.boundingRect(cnt)
                            if rect[2] > 0 and rect[3] > 0:  # Valid rectangle
                                # Simple center placement
                                center_x = x + w // 2
                                center_y = y + h // 2
                                
                                # Draw simple crack indicator
                                cv2.circle(canvas, (center_x, center_y), 5, (0, 0, 255), -1)
                                cv2.putText(canvas, label, (center_x + 10, center_y), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                except Exception as e:
                    print(f"Error processing cracks for section {i+1}: {e}")
            
            print("Crack map creation completed")
            return canvas
            
        except Exception as e:
            print(f"Error creating architectural crack map: {e}")
            # Create minimal fallback map
            fallback_canvas = np.ones((400, 600, 3), dtype=np.uint8) * 255
            cv2.putText(fallback_canvas, "ERROR GENERATING MAP", (50, 200), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return fallback_canvas

import cv2
import numpy as np
from typing import List, Tuple, Optional
import logging
import os
import re

class ObjectDetector:
    """
    A class for detecting objects (people, vehicles) in video frames using pre-trained models.
    Uses OpenCV's DNN module with YOLO or other pre-trained models.
    Includes vehicle detection and license plate recognition capabilities.
    """
    
    def __init__(self, model_type: str = "yolo", confidence_threshold: float = 0.5):
        """
        Initialize the ObjectDetector.
        
        Args:
            model_type: Type of model to use ("yolo" or "ssd")
            confidence_threshold: Minimum confidence for detections
        """
        self.logger = logging.getLogger(__name__)
        self.confidence_threshold = confidence_threshold
        self.model_type = model_type
        
        # Initialize model
        self.net = None
        self.output_layers = None
        self.class_names = []
        
        # Vehicle detection classes
        self.vehicle_classes = ['car', 'truck', 'bus', 'motorcycle', 'bicycle']
        
        # License plate detection
        self.plate_cascade = None
        self._load_license_plate_cascade()
        
        self._load_model()
    
    def _load_license_plate_cascade(self):
        """Load license plate detection cascade classifier."""
        try:
            # Try to load OpenCV's built-in license plate cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'
            if os.path.exists(cascade_path):
                self.plate_cascade = cv2.CascadeClassifier(cascade_path)
                self.logger.info("Loaded license plate cascade classifier")
            else:
                self.logger.warning("License plate cascade not found, using alternative method")
                self.plate_cascade = None
        except Exception as e:
            self.logger.warning(f"Could not load license plate cascade: {e}")
            self.plate_cascade = None
    
    def _load_model(self):
        """Load the pre-trained detection model."""
        try:
            if self.model_type == "yolo":
                self._load_yolo_model()
            elif self.model_type == "ssd":
                self._load_ssd_model()
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
                
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            # Fallback to a simpler approach
            self._load_fallback_model()
    
    def _load_yolo_model(self):
        """Load YOLO model for object detection."""
        # YOLO configuration
        config_path = "yolov3.cfg"
        weights_path = "yolov3.weights"
        names_path = "coco.names"
        
        # Check if model files exist, if not, use OpenCV's built-in YOLO
        if not os.path.exists(config_path):
            # Use OpenCV's built-in YOLO model
            self.net = cv2.dnn.readNetFromDarknet(
                "yolov3.cfg", 
                "yolov3.weights"
            )
        else:
            self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
        
        # Get output layer names
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        
        # Load class names
        if os.path.exists(names_path):
            with open(names_path, 'r') as f:
                self.class_names = [line.strip() for line in f.readlines()]
        else:
            # Default COCO classes
            self.class_names = [
                'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
                'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
                'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
                'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
                'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
                'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
                'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
                'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
                'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
                'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
            ]
    
    def _load_ssd_model(self):
        """Load SSD model for object detection."""
        # SSD MobileNet configuration
        prototxt_path = "MobileNetSSD_deploy.prototxt"
        model_path = "MobileNetSSD_deploy.caffemodel"
        
        if os.path.exists(prototxt_path) and os.path.exists(model_path):
            self.net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
        else:
            # Use a simpler approach if model files don't exist
            self.logger.warning("SSD model files not found, using fallback approach")
            self._load_fallback_model()
            return
        
        # SSD class names
        self.class_names = [
            'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
            'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant',
            'sheep', 'sofa', 'train', 'tvmonitor'
        ]
    
    def _load_fallback_model(self):
        """Load a fallback model using OpenCV's HOG descriptor for person detection."""
        self.logger.info("Using HOG person detector as fallback")
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    
    def detect_objects(self, frame: np.ndarray) -> List[Tuple[np.ndarray, float, str, Tuple[int, int, int, int]]]:
        """
        Detect objects in a frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of tuples: (cropped_object, confidence, class_name, bbox)
        """
        if self.net is not None:
            return self._detect_with_dnn(frame)
        else:
            return self._detect_with_hog(frame)
    
    def _detect_with_dnn(self, frame: np.ndarray) -> List[Tuple[np.ndarray, float, str, Tuple[int, int, int, int]]]:
        """Detect objects using DNN model."""
        height, width = frame.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        
        # Forward pass
        outputs = self.net.forward(self.output_layers)
        
        # Process detections
        detections = []
        boxes = []
        confidences = []
        class_ids = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > self.confidence_threshold:
                    # YOLO returns center coordinates and dimensions
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    # Rectangle coordinates
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply non-maximum suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, 0.4)
        
        for i in indices:
            if isinstance(i, list):
                i = i[0]
            
            x, y, w, h = boxes[i]
            confidence = confidences[i]
            class_id = class_ids[i]
            
            # Ensure coordinates are within frame bounds
            x = max(0, x)
            y = max(0, y)
            w = min(w, width - x)
            h = min(h, height - y)
            
            if w > 0 and h > 0:
                # Crop the detected object
                cropped = frame[y:y+h, x:x+w]
                
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
                bbox = (x, y, w, h)
                
                detections.append((cropped, confidence, class_name, bbox))
        
        return detections
    
    def _detect_with_hog(self, frame: np.ndarray) -> List[Tuple[np.ndarray, float, str, Tuple[int, int, int, int]]]:
        """Detect people using HOG descriptor."""
        detections = []
        
        # Detect people
        boxes, weights = self.hog.detectMultiScale(
            frame, 
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05
        )
        
        for (x, y, w, h), confidence in zip(boxes, weights):
            if confidence > self.confidence_threshold:
                # Crop the detected person
                cropped = frame[y:y+h, x:x+w]
                bbox = (x, y, w, h)
                
                detections.append((cropped, float(confidence), "person", bbox))
        
        return detections
    
    def detect_people(self, frame: np.ndarray) -> List[Tuple[np.ndarray, float, Tuple[int, int, int, int]]]:
        """
        Detect only people in a frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of tuples: (cropped_person, confidence, bbox)
        """
        detections = self.detect_objects(frame)
        
        # Filter for people only
        people = []
        for cropped, confidence, class_name, bbox in detections:
            if class_name.lower() in ['person', 'people']:
                people.append((cropped, confidence, bbox))
        
        return people
    
    def detect_vehicles(self, frame: np.ndarray) -> List[Tuple[np.ndarray, float, str, Tuple[int, int, int, int]]]:
        """
        Detect vehicles in a frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of tuples: (cropped_vehicle, confidence, vehicle_type, bbox)
        """
        detections = self.detect_objects(frame)
        
        # Filter for vehicles only
        vehicles = []
        for cropped, confidence, class_name, bbox in detections:
            if class_name.lower() in self.vehicle_classes:
                vehicles.append((cropped, confidence, class_name, bbox))
        
        return vehicles
    
    def detect_license_plates(self, frame: np.ndarray) -> List[Tuple[np.ndarray, float, str, Tuple[int, int, int, int]]]:
        """
        Detect license plates in a frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of tuples: (cropped_plate, confidence, plate_text, bbox)
        """
        plates = []
        
        if self.plate_cascade is None:
            # Fallback method using contour detection
            return self._detect_plates_contour(frame)
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect license plates
        plate_rects = self.plate_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        for (x, y, w, h) in plate_rects:
            # Crop the license plate region
            plate_roi = frame[y:y+h, x:x+w]
            
            # Try to extract text from the plate
            plate_text = self._extract_plate_text(plate_roi)
            
            # Calculate confidence based on plate size and aspect ratio
            aspect_ratio = w / h
            confidence = 0.7 if 2.0 <= aspect_ratio <= 5.0 else 0.3
            
            plates.append((plate_roi, confidence, plate_text, (x, y, w, h)))
        
        return plates
    
    def _detect_plates_contour(self, frame: np.ndarray) -> List[Tuple[np.ndarray, float, str, Tuple[int, int, int, int]]]:
        """
        Detect license plates using contour detection as fallback.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of tuples: (cropped_plate, confidence, plate_text, bbox)
        """
        plates = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by size and aspect ratio (typical license plate characteristics)
            aspect_ratio = w / h
            area = w * h
            
            if (2.0 <= aspect_ratio <= 5.0 and 
                1000 <= area <= 50000 and 
                w >= 60 and h >= 20):
                
                # Crop the potential license plate region
                plate_roi = frame[y:y+h, x:x+w]
                
                # Try to extract text
                plate_text = self._extract_plate_text(plate_roi)
                
                # Calculate confidence
                confidence = 0.5 if plate_text else 0.3
                
                plates.append((plate_roi, confidence, plate_text, (x, y, w, h)))
        
        return plates
    
    def _extract_plate_text(self, plate_image: np.ndarray) -> str:
        """
        Extract text from license plate image using OCR-like approach.
        
        Args:
            plate_image: License plate image
            
        Returns:
            Extracted text (if any)
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
            
            # Apply threshold to get binary image
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Apply morphological operations to clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            # Find contours (potential characters)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours by size (character-like)
            characters = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if 5 <= w <= 50 and 10 <= h <= 50:  # Typical character size
                    characters.append((x, y, w, h))
            
            # Sort characters by x-coordinate (left to right)
            characters.sort(key=lambda c: c[0])
            
            # For now, return a placeholder (in a real implementation, you'd use OCR)
            if len(characters) >= 3:  # At least 3 characters detected
                return f"PLATE_{len(characters)}CHARS"
            
            return ""
            
        except Exception as e:
            self.logger.debug(f"Error extracting plate text: {e}")
            return ""
    
    def detect_vehicles_with_plates(self, frame: np.ndarray) -> List[Tuple[np.ndarray, float, str, str, Tuple[int, int, int, int]]]:
        """
        Detect vehicles and their license plates in a frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of tuples: (cropped_vehicle, confidence, vehicle_type, plate_text, bbox)
        """
        vehicles = self.detect_vehicles(frame)
        plates = self.detect_license_plates(frame)
        
        # Match vehicles with plates based on proximity
        vehicle_plate_matches = []
        
        for vehicle_crop, vehicle_conf, vehicle_type, vehicle_bbox in vehicles:
            vx, vy, vw, vh = vehicle_bbox
            
            # Find the closest plate to this vehicle
            best_plate = None
            best_distance = float('inf')
            
            for plate_crop, plate_conf, plate_text, plate_bbox in plates:
                px, py, pw, ph = plate_bbox
                
                # Calculate distance between vehicle and plate centers
                v_center_x = vx + vw // 2
                v_center_y = vy + vh // 2
                p_center_x = px + pw // 2
                p_center_y = py + ph // 2
                
                distance = np.sqrt((v_center_x - p_center_x)**2 + (v_center_y - p_center_y)**2)
                
                # Check if plate is within vehicle bounds or very close
                if (distance < max(vw, vh) * 0.8 or 
                    (px >= vx and py >= vy and px + pw <= vx + vw and py + ph <= vy + vh)):
                    
                    if distance < best_distance:
                        best_distance = distance
                        best_plate = (plate_text, plate_conf)
            
            # Add vehicle with its plate (if found)
            plate_text = best_plate[0] if best_plate else "NO_PLATE"
            plate_conf = best_plate[1] if best_plate else 0.0
            
            vehicle_plate_matches.append((vehicle_crop, vehicle_conf, vehicle_type, plate_text, vehicle_bbox))
        
        return vehicle_plate_matches


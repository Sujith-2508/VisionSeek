import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
from typing import List, Tuple, Optional
import logging
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
import os

class ReIDModel:
    """
    A class for person re-identification using deep learning-based feature extraction.
    Uses pre-trained CNN models to extract feature vectors and perform similarity matching.
    """
    
    def __init__(self, model_name: str = "resnet50", feature_dim: int = 2048):
        """
        Initialize the ReID model.
        
        Args:
            model_name: Name of the pre-trained model to use
            feature_dim: Dimension of the feature vector
        """
        self.logger = logging.getLogger(__name__)
        self.model_name = model_name
        self.feature_dim = feature_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model and transforms
        self.model = None
        self.transform = None
        
        self._load_model()
        self._setup_transforms()
    
    def _load_model(self):
        """Load the pre-trained CNN model for feature extraction."""
        try:
            if self.model_name == "resnet50":
                self.model = models.resnet50(pretrained=True)
                # Remove the final classification layer
                self.model = nn.Sequential(*list(self.model.children())[:-1])
            elif self.model_name == "resnet18":
                self.model = models.resnet18(pretrained=True)
                self.model = nn.Sequential(*list(self.model.children())[:-1])
            elif self.model_name == "vgg16":
                self.model = models.vgg16(pretrained=True)
                # Remove the final classification layer
                self.model.classifier = nn.Sequential(*list(self.model.classifier.children())[:-1])
            else:
                raise ValueError(f"Unsupported model: {self.model_name}")
            
            # Set model to evaluation mode and move to device
            self.model.eval()
            self.model.to(self.device)
            
            self.logger.info(f"Loaded {self.model_name} model on {self.device}")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            # Fallback to a simpler approach
            self._load_fallback_model()
    
    def _load_fallback_model(self):
        """Load a fallback model using a simpler approach."""
        self.logger.info("Using fallback feature extraction method")
        self.model = None
    
    def _setup_transforms(self):
        """Setup image transformations for the model."""
        if self.model_name in ["resnet50", "resnet18"]:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        elif self.model_name == "vgg16":
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            # Fallback transform
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor()
            ])
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract feature vector from an image.
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            Feature vector as numpy array
        """
        if self.model is not None:
            return self._extract_features_dnn(image)
        else:
            return self._extract_features_fallback(image)
    
    def _extract_features_dnn(self, image: np.ndarray) -> np.ndarray:
        """Extract features using the pre-trained CNN model."""
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(image_rgb)
            
            # Apply transformations
            if self.transform:
                tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            else:
                # Fallback transform
                tensor = transforms.ToTensor()(pil_image).unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model(tensor)
                
                # Flatten the features
                if self.model_name in ["resnet50", "resnet18"]:
                    features = features.view(features.size(0), -1)
                elif self.model_name == "vgg16":
                    features = features.view(features.size(0), -1)
                
                # Convert to numpy
                features = features.cpu().numpy().flatten()
                
                # Normalize features
                features = features / (np.linalg.norm(features) + 1e-8)
                
                return features
                
        except Exception as e:
            self.logger.error(f"Error extracting features with DNN: {e}")
            return self._extract_features_fallback(image)
    
    def _extract_features_fallback(self, image: np.ndarray) -> np.ndarray:
        """Extract features using a simple histogram-based approach."""
        try:
            # Resize image
            resized = cv2.resize(image, (224, 224))
            
            # Convert to different color spaces
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
            
            # Extract histograms
            gray_hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
            h_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv], [1], None, [256], [0, 256]).flatten()
            v_hist = cv2.calcHist([hsv], [2], None, [256], [0, 256]).flatten()
            
            # Combine histograms
            features = np.concatenate([gray_hist, h_hist, s_hist, v_hist])
            
            # Normalize
            features = features / (np.linalg.norm(features) + 1e-8)
            
            return features
            
        except Exception as e:
            self.logger.error(f"Error in fallback feature extraction: {e}")
            # Return a zero vector as last resort
            return np.zeros(948)  # Size of combined histograms
    
    def compute_similarity(self, features1: np.ndarray, features2: np.ndarray) -> float:
        """
        Compute similarity between two feature vectors.
        
        Args:
            features1: First feature vector
            features2: Second feature vector
            
        Returns:
            Similarity score (0-1, higher is more similar)
        """
        try:
            # Ensure both features have the same dimension
            min_dim = min(len(features1), len(features2))
            features1 = features1[:min_dim]
            features2 = features2[:min_dim]
            
            # Compute cosine similarity
            similarity = cosine_similarity(
                features1.reshape(1, -1), 
                features2.reshape(1, -1)
            )[0][0]
            
            # Convert to 0-1 range (cosine similarity is -1 to 1)
            similarity = (similarity + 1) / 2
            
            return float(similarity)
            
        except Exception as e:
            self.logger.error(f"Error computing similarity: {e}")
            return 0.0
    
    def find_matches(self, query_features: np.ndarray, 
                    candidate_features: List[np.ndarray], 
                    threshold: float = 0.7) -> List[Tuple[int, float]]:
        """
        Find matches for query features among candidates.
        
        Args:
            query_features: Feature vector of the query image
            candidate_features: List of feature vectors from video frames
            threshold: Minimum similarity threshold for matches
            
        Returns:
            List of tuples: (candidate_index, similarity_score)
        """
        matches = []
        
        for i, candidate_feat in enumerate(candidate_features):
            similarity = self.compute_similarity(query_features, candidate_feat)
            
            if similarity >= threshold:
                matches.append((i, similarity))
        
        # Sort by similarity score (descending)
        matches.sort(key=lambda x: x[1], reverse=True)
        
        return matches
    
    def extract_query_features(self, image_path: str) -> np.ndarray:
        """
        Extract features from a query image file.
        
        Args:
            image_path: Path to the query image
            
        Returns:
            Feature vector as numpy array
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Extract features
            features = self.extract_features(image)
            
            return features
            
        except Exception as e:
            self.logger.error(f"Error extracting query features: {e}")
            raise
    
    def extract_video_features(self, video_path: str, 
                             frame_interval: int = 1) -> List[Tuple[int, np.ndarray]]:
        """
        Extract features from video frames.
        
        Args:
            video_path: Path to the video file
            frame_interval: Process every nth frame
            
        Returns:
            List of tuples: (frame_number, features)
        """
        features_list = []
        
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                raise ValueError(f"Could not open video: {video_path}")
            
            frame_count = 0
            processed_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    # Extract features from frame
                    features = self.extract_features(frame)
                    features_list.append((frame_count, features))
                    processed_count += 1
                    
                    if processed_count % 100 == 0:
                        self.logger.info(f"Processed {processed_count} frames for feature extraction")
                
                frame_count += 1
            
            cap.release()
            
            self.logger.info(f"Extracted features from {len(features_list)} frames")
            return features_list
            
        except Exception as e:
            self.logger.error(f"Error extracting video features: {e}")
            return []


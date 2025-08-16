import cv2
import numpy as np
from typing import Tuple, Optional
import logging

class VideoEnhancer:
    """
    A class for enhancing video quality through various image processing techniques.
    Implements noise reduction, sharpening, contrast adjustment, and super-resolution.
    """
    
    def __init__(self, enhancement_level: str = "medium"):
        """
        Initialize the VideoEnhancer with enhancement parameters.
        
        Args:
            enhancement_level: Level of enhancement ("low", "medium", "high")
        """
        self.logger = logging.getLogger(__name__)
        self.enhancement_level = enhancement_level
        
        # Enhancement parameters based on level
        self.enhancement_params = {
            "low": {
                "bilateral_d": 5,
                "bilateral_sigma_color": 50,
                "bilateral_sigma_space": 50,
                "sharpen_amount": 1.2,
                "clahe_clip_limit": 1.5,
                "clahe_tile_size": (8, 8)
            },
            "medium": {
                "bilateral_d": 9,
                "bilateral_sigma_color": 75,
                "bilateral_sigma_space": 75,
                "sharpen_amount": 1.5,
                "clahe_clip_limit": 2.0,
                "clahe_tile_size": (8, 8)
            },
            "high": {
                "bilateral_d": 15,
                "bilateral_sigma_color": 100,
                "bilateral_sigma_space": 100,
                "sharpen_amount": 1.8,
                "clahe_clip_limit": 3.0,
                "clahe_tile_size": (6, 6)
            }
        }
        
        self.params = self.enhancement_params.get(enhancement_level, self.enhancement_params["medium"])
        
    def enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply a sequence of enhancement techniques to a single frame.
        
        Args:
            frame: Input frame as numpy array (BGR format)
            
        Returns:
            Enhanced frame as numpy array
        """
        try:
            # Step 1: Noise reduction using bilateral filter
            denoised = self._reduce_noise(frame)
            
            # Step 2: Sharpening using unsharp mask
            sharpened = self._sharpen_frame(denoised)
            
            # Step 3: Contrast adjustment using CLAHE
            enhanced = self._adjust_contrast(sharpened)
            
            # Step 4: Additional enhancement for better person detection
            final_enhanced = self._additional_enhancement(enhanced)
            
            return final_enhanced
            
        except Exception as e:
            self.logger.error(f"Error enhancing frame: {e}")
            return frame
    
    def _reduce_noise(self, frame: np.ndarray) -> np.ndarray:
        """
        Reduce noise using bilateral filter with adaptive parameters.
        
        Args:
            frame: Input frame
            
        Returns:
            Denoised frame
        """
        # Bilateral filter preserves edges while reducing noise
        denoised = cv2.bilateralFilter(
            frame, 
            d=self.params["bilateral_d"], 
            sigmaColor=self.params["bilateral_sigma_color"], 
            sigmaSpace=self.params["bilateral_sigma_space"]
        )
        
        # Additional noise reduction for very noisy frames
        if self.enhancement_level == "high":
            # Apply additional Gaussian blur for very noisy frames
            denoised = cv2.GaussianBlur(denoised, (3, 3), 0.5)
        
        return denoised
    
    def _sharpen_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Sharpen frame using unsharp mask technique with adaptive parameters.
        
        Args:
            frame: Input frame
            
        Returns:
            Sharpened frame
        """
        # Create Gaussian blur
        blurred = cv2.GaussianBlur(frame, (0, 0), 2.0)
        
        # Unsharp mask: original + (original - blurred) * amount
        sharpened = cv2.addWeighted(
            frame, 
            self.params["sharpen_amount"], 
            blurred, 
            -(self.params["sharpen_amount"] - 1), 
            0
        )
        
        # Ensure values are in valid range
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        
        return sharpened
    
    def _adjust_contrast(self, frame: np.ndarray) -> np.ndarray:
        """
        Adjust contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with improved contrast
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(
            clipLimit=self.params["clahe_clip_limit"], 
            tileGridSize=self.params["clahe_tile_size"]
        )
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to BGR
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def _additional_enhancement(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply additional enhancements for better person detection.
        
        Args:
            frame: Input frame
            
        Returns:
            Further enhanced frame
        """
        # Enhance edges for better person detection
        if self.enhancement_level in ["medium", "high"]:
            # Convert to grayscale for edge detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect edges
            edges = cv2.Canny(gray, 50, 150)
            
            # Dilate edges slightly
            kernel = np.ones((2, 2), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)
            
            # Convert edges back to BGR
            edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            
            # Blend edges with original frame for better definition
            alpha = 0.1 if self.enhancement_level == "medium" else 0.15
            enhanced = cv2.addWeighted(frame, 1 - alpha, edges_bgr, alpha, 0)
            
            return enhanced
        
        return frame
    
    def enhance_video(self, video_path: str, output_path: Optional[str] = None) -> str:
        """
        Enhance an entire video file and save the result.
        
        Args:
            video_path: Path to input video file
            output_path: Path for output video (optional)
            
        Returns:
            Path to enhanced video file
        """
        if output_path is None:
            output_path = video_path.replace('.', '_enhanced.')
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        self.logger.info(f"Enhancing video: {video_path}")
        self.logger.info(f"Enhancement level: {self.enhancement_level}")
        self.logger.info(f"Total frames: {total_frames}, FPS: {fps}, Resolution: {width}x{height}")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Enhance frame
            enhanced_frame = self.enhance_frame(frame)
            
            # Write enhanced frame
            out.write(enhanced_frame)
            
            frame_count += 1
            if frame_count % 100 == 0:
                self.logger.info(f"Processed {frame_count}/{total_frames} frames")
        
        # Clean up
        cap.release()
        out.release()
        
        self.logger.info(f"Video enhancement completed. Output saved to: {output_path}")
        return output_path
    
    def get_frame_enhancer(self):
        """
        Get a function that can be used to enhance individual frames.
        
        Returns:
            Function that takes a frame and returns enhanced frame
        """
        return self.enhance_frame
    
    def set_enhancement_level(self, level: str):
        """
        Set the enhancement level.
        
        Args:
            level: Enhancement level ("low", "medium", "high")
        """
        if level in self.enhancement_params:
            self.enhancement_level = level
            self.params = self.enhancement_params[level]
            self.logger.info(f"Enhancement level set to: {level}")
        else:
            self.logger.warning(f"Invalid enhancement level: {level}. Using medium.")
            self.enhancement_level = "medium"
            self.params = self.enhancement_params["medium"]

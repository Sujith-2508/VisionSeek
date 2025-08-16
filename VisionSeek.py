#!/usr/bin/env python3
"""
VisionSeek - A computer vision application for video enhancement and person/object re-identification.

This application enhances video quality and searches for specific persons or objects
from a query image within the video data.
"""

import cv2
import numpy as np
import os
import sys
import logging
import time
import subprocess
import platform
from typing import List, Tuple, Optional
from tqdm import tqdm

# Import our custom modules
from video_enhancer import VideoEnhancer
from object_detector import ObjectDetector
from re_id_model import ReIDModel

class VisionSeek:
    """
    Main VisionSeek application class that orchestrates video enhancement and re-identification.
    """
    
    def __init__(self, similarity_threshold: float = 0.7, confidence_threshold: float = 0.5, auto_popup: bool = True):
        """
        Initialize VisionSeek application.
        
        Args:
            similarity_threshold: Minimum similarity score for matches
            confidence_threshold: Minimum confidence for object detection
            auto_popup: Whether to automatically display found images
        """
        self.similarity_threshold = similarity_threshold
        self.confidence_threshold = confidence_threshold
        self.auto_popup = auto_popup
        self.popup_count = 0  # Track number of popups shown
        self.max_popups = 2   # Maximum number of popups to show
        
        # Setup logging
        self._setup_logging()
        
        # Initialize components
        self.logger.info("Initializing VisionSeek components...")
        self.video_enhancer = VideoEnhancer()
        self.object_detector = ObjectDetector(confidence_threshold=confidence_threshold)
        self.re_id_model = ReIDModel()
        
        self.logger.info("VisionSeek initialization completed")
    
    def _setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler('visionseek.log')
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def _popup_image(self, image_path: str, title: str = "VisionSeek - Person Found"):
        """
        Automatically display an image using the system's default image viewer.
        Limited to first 2 matches only.
        
        Args:
            image_path: Path to the image file
            title: Title for the popup window
        """
        if not self.auto_popup or self.popup_count >= self.max_popups:
            return
            
        try:
            system = platform.system()
            
            if system == "Windows":
                # Windows - use default image viewer
                os.startfile(image_path)
            elif system == "Darwin":  # macOS
                # macOS - use open command
                subprocess.run(["open", image_path], check=True)
            elif system == "Linux":
                # Linux - try different image viewers
                viewers = ["xdg-open", "display", "eog", "gwenview", "feh"]
                for viewer in viewers:
                    try:
                        subprocess.run([viewer, image_path], check=True)
                        break
                    except (subprocess.CalledProcessError, FileNotFoundError):
                        continue
                else:
                    self.logger.warning("No image viewer found on Linux system")
            
            self.popup_count += 1
            self.logger.info(f"Displayed image: {image_path} (Popup {self.popup_count}/{self.max_popups})")
            
        except Exception as e:
            self.logger.warning(f"Could not display image {image_path}: {e}")
    
    def _validate_inputs(self, video_path: str, image_path: str) -> bool:
        """
        Validate input files.
        
        Args:
            video_path: Path to video file
            image_path: Path to query image
            
        Returns:
            True if inputs are valid, False otherwise
        """
        # Check if files exist
        if not os.path.exists(video_path):
            self.logger.error(f"Video file not found: {video_path}")
            return False
        
        if not os.path.exists(image_path):
            self.logger.error(f"Image file not found: {image_path}")
            return False
        
        # Check file sizes
        video_size = os.path.getsize(video_path) / (1024 * 1024 * 1024)  # GB
        image_size = os.path.getsize(image_path) / (1024 * 1024)  # MB
        
        if video_size > 1.0:
            self.logger.warning(f"Video file is large ({video_size:.2f} GB). Processing may take time.")
        
        if image_size > 50:
            self.logger.warning(f"Image file is large ({image_size:.2f} MB). Processing may take time.")
        
        return True
    
    def _create_output_directory(self) -> str:
        """
        Create output directory for found frames.
        
        Returns:
            Path to created directory
        """
        output_dir = "found_frames"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            self.logger.info(f"Created output directory: {output_dir}")
        
        return output_dir
    
    def _save_matched_frame(self, frame: np.ndarray, frame_number: int, 
                           bbox: Tuple[int, int, int, int], confidence: float,
                           output_dir: str, fps: float) -> str:
        """
        Save a frame WITHOUT bounding box (clean version for storage).
        
        Args:
            frame: Video frame
            frame_number: Frame number
            bbox: Bounding box coordinates (x, y, w, h) - not used for storage
            confidence: Similarity confidence score
            output_dir: Output directory path
            fps: Frames per second
            
        Returns:
            Path to saved frame
        """
        # Save the frame as-is (no bounding box, no annotations)
        seconds = frame_number / fps
        filename = f"person_found_{seconds:.1f}s_conf_{confidence:.3f}.jpg"
        filepath = os.path.join(output_dir, filename)
        cv2.imwrite(filepath, frame)
        
        return filepath
    
    def _create_comparison_image(self, query_image: np.ndarray, matched_frame: np.ndarray,
                                bbox: Tuple[int, int, int, int], confidence: float,
                                seconds: float, output_dir: str) -> str:
        """
        Create a side-by-side comparison image (split screen) WITHOUT green bounding box.
        
        Args:
            query_image: The original query image
            matched_frame: The video frame where person was found
            bbox: Bounding box coordinates (not used for display)
            confidence: Similarity confidence score
            seconds: Timestamp in seconds
            output_dir: Output directory path
            
        Returns:
            Path to saved comparison image
        """
        # Resize both images to same height for comparison
        target_height = 400
        query_h, query_w = query_image.shape[:2]
        frame_h, frame_w = matched_frame.shape[:2]
        
        # Calculate new widths maintaining aspect ratio
        query_new_w = int((target_height / query_h) * query_w)
        frame_new_w = int((target_height / frame_h) * frame_w)
        
        # Resize images
        query_resized = cv2.resize(query_image, (query_new_w, target_height))
        frame_resized = cv2.resize(matched_frame, (frame_new_w, target_height))
        
        # Create side-by-side comparison WITHOUT green bounding box
        comparison_width = query_new_w + frame_new_w
        comparison = np.zeros((target_height, comparison_width, 3), dtype=np.uint8)
        
        # Place query image on left
        comparison[:, :query_new_w] = query_resized
        
        # Place matched frame on right (clean, no bounding box)
        comparison[:, query_new_w:] = frame_resized
        
        # Add labels
        cv2.putText(comparison, "QUERY IMAGE", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(comparison, f"FOUND AT {seconds:.1f}s", (query_new_w + 10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Add confidence score
        cv2.putText(comparison, f"Confidence: {confidence:.3f}", (query_new_w + 10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add "PERSON FOUND" indicator
        cv2.putText(comparison, "PERSON FOUND", (query_new_w + 10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Save comparison image
        filename = f"comparison_{seconds:.1f}s_conf_{confidence:.3f}.jpg"
        filepath = os.path.join(output_dir, filename)
        cv2.imwrite(filepath, comparison)
        
        return filepath
    
    def _calculate_timestamp_seconds(self, frame_number: int, fps: float) -> float:
        """
        Calculate timestamp in seconds from frame number.
        
        Args:
            frame_number: Frame number
            fps: Frames per second
            
        Returns:
            Timestamp in seconds
        """
        return frame_number / fps
    
    def process_video(self, video_path: str, image_path: str, detection_type: str = "person") -> List[Tuple[int, float, float]]:
        """
        Main processing function that enhances video and searches for the query object.
        
        Args:
            video_path: Path to input video
            image_path: Path to query image
            detection_type: Type of detection ("person" or "vehicle")
            
        Returns:
            List of matches: (frame_number, confidence, seconds)
        """
        # Validate inputs
        if not self._validate_inputs(video_path, image_path):
            return []
        
        # Create output directory
        output_dir = self._create_output_directory()
        
        # Load query image for comparison
        query_image = cv2.imread(image_path)
        if query_image is None:
            self.logger.error(f"Could not load query image: {image_path}")
            return []
        
        # Extract features from query image
        self.logger.info("Extracting features from query image...")
        query_features = self.re_id_model.extract_query_features(image_path)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.logger.error(f"Could not open video: {video_path}")
            return []
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        self.logger.info(f"Processing video: {total_frames} frames at {fps:.2f} FPS")
        self.logger.info("Enhancing video quality for better detection...")
        self.logger.info(f"Detection type: {detection_type}")
        
        # Process frames
        matches = []
        frame_count = 0
        
        with tqdm(total=total_frames, desc="Processing frames") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Enhance frame for better quality
                enhanced_frame = self.video_enhancer.enhance_frame(frame)
                
                if detection_type == "person":
                    # Detect people in the enhanced frame
                    detections = self.object_detector.detect_people(enhanced_frame)
                    
                    # Check each detection for similarity with query
                    for cropped_person, detection_confidence, bbox in detections:
                        # Extract features from detected person
                        person_features = self.re_id_model.extract_features(cropped_person)
                        
                        # Compute similarity with query
                        similarity = self.re_id_model.compute_similarity(query_features, person_features)
                        
                        # Check if similarity meets threshold
                        if similarity >= self.similarity_threshold:
                            matches.extend(self._process_match(
                                enhanced_frame, frame_count, bbox, similarity, 
                                query_image, output_dir, fps, "PERSON"
                            ))
                
                elif detection_type == "vehicle":
                    # Detect vehicles with license plates
                    vehicle_detections = self.object_detector.detect_vehicles_with_plates(enhanced_frame)
                    
                    # Check each vehicle detection for similarity with query
                    for cropped_vehicle, vehicle_confidence, vehicle_type, plate_text, bbox in vehicle_detections:
                        # Extract features from detected vehicle
                        vehicle_features = self.re_id_model.extract_features(cropped_vehicle)
                        
                        # Compute similarity with query
                        similarity = self.re_id_model.compute_similarity(query_features, vehicle_features)
                        
                        # Check if similarity meets threshold
                        if similarity >= self.similarity_threshold:
                            matches.extend(self._process_match(
                                enhanced_frame, frame_count, bbox, similarity, 
                                query_image, output_dir, fps, "VEHICLE", 
                                vehicle_type=vehicle_type, plate_text=plate_text
                            ))
                
                frame_count += 1
                pbar.update(1)
                
                # Progress update every 100 frames
                if frame_count % 100 == 0:
                    self.logger.info(f"Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        
        # Sort matches by confidence (descending)
        matches.sort(key=lambda x: x[1], reverse=True)
        
        return matches
    
    def _process_match(self, enhanced_frame: np.ndarray, frame_count: int, bbox: Tuple[int, int, int, int], 
                      similarity: float, query_image: np.ndarray, output_dir: str, fps: float, 
                      detection_type: str, vehicle_type: str = "", plate_text: str = "") -> List[Tuple[int, float, float]]:
        """
        Process a detected match and save/store results.
        
        Args:
            enhanced_frame: Enhanced video frame
            frame_count: Frame number
            bbox: Bounding box coordinates
            similarity: Similarity confidence score
            query_image: Query image
            output_dir: Output directory
            fps: Frames per second
            detection_type: Type of detection ("PERSON" or "VEHICLE")
            vehicle_type: Type of vehicle (if applicable)
            plate_text: License plate text (if applicable)
            
        Returns:
            List of matches
        """
        matches = []
        
        # Calculate timestamp in seconds
        seconds = self._calculate_timestamp_seconds(frame_count, fps)
        
        # Save matched frame WITHOUT bounding box (clean version)
        saved_path = self._save_matched_frame(
            enhanced_frame, frame_count, bbox, similarity, output_dir, fps
        )
        
        # Create side-by-side comparison (no green box)
        comparison_path = self._create_comparison_image(
            query_image, enhanced_frame, bbox, similarity, seconds, output_dir
        )
        
        matches.append((frame_count, similarity, seconds))
        
        # Display images automatically (limited to first 2)
        if self.popup_count < self.max_popups:
            if detection_type == "PERSON":
                print(f"\n🎯 PERSON FOUND! At {seconds:.1f}s, Confidence: {similarity:.3f}")
            else:
                print(f"\n🚗 VEHICLE FOUND! At {seconds:.1f}s, Confidence: {similarity:.3f}")
                if vehicle_type:
                    print(f"   Vehicle Type: {vehicle_type}")
                if plate_text and plate_text != "NO_PLATE":
                    print(f"   License Plate: {plate_text}")
            
            print("📸 Displaying results...")
            
            # Popup the comparison image (split screen, no green box)
            title = f"VisionSeek - {detection_type} Found at {seconds:.1f}s"
            self._popup_image(comparison_path, title)
            
            # Small delay to prevent overwhelming the system
            time.sleep(0.5)
        else:
            if detection_type == "PERSON":
                print(f"\n🎯 PERSON FOUND! At {seconds:.1f}s, Confidence: {similarity:.3f} (Stored in found_frames)")
            else:
                print(f"\n🚗 VEHICLE FOUND! At {seconds:.1f}s, Confidence: {similarity:.3f} (Stored in found_frames)")
        
        self.logger.info(f"{detection_type} FOUND! At {seconds:.1f}s, Confidence: {similarity:.3f}")
        
        return matches
    
    def process_vehicle_video(self, video_path: str, vehicle_image_path: str, 
                            target_plate: str = "") -> List[Tuple[int, float, float, str, str]]:
        """
        Process video specifically for vehicle detection with license plate matching.
        
        Args:
            video_path: Path to input video
            vehicle_image_path: Path to query vehicle image
            target_plate: Target license plate number to search for (optional)
            
        Returns:
            List of matches: (frame_number, confidence, seconds, vehicle_type, plate_text)
        """
        # Validate inputs
        if not self._validate_inputs(video_path, vehicle_image_path):
            return []
        
        # Create output directory
        output_dir = self._create_output_directory()
        
        # Load query vehicle image
        query_image = cv2.imread(vehicle_image_path)
        if query_image is None:
            self.logger.error(f"Could not load vehicle image: {vehicle_image_path}")
            return []
        
        # Extract features from query vehicle image
        self.logger.info("Extracting features from query vehicle image...")
        query_features = self.re_id_model.extract_query_features(vehicle_image_path)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.logger.error(f"Could not open video: {video_path}")
            return []
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        self.logger.info(f"Processing video for vehicle detection: {total_frames} frames at {fps:.2f} FPS")
        if target_plate:
            self.logger.info(f"Searching for vehicle with license plate: {target_plate}")
        
        # Process frames
        matches = []
        frame_count = 0
        
        with tqdm(total=total_frames, desc="Processing frames") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Enhance frame for better quality
                enhanced_frame = self.video_enhancer.enhance_frame(frame)
                
                # Detect vehicles with license plates
                vehicle_detections = self.object_detector.detect_vehicles_with_plates(enhanced_frame)
                
                # Check each vehicle detection
                for cropped_vehicle, vehicle_confidence, vehicle_type, plate_text, bbox in vehicle_detections:
                    # Extract features from detected vehicle
                    vehicle_features = self.re_id_model.extract_features(cropped_vehicle)
                    
                    # Compute similarity with query
                    similarity = self.re_id_model.compute_similarity(query_features, vehicle_features)
                    
                    # Check if similarity meets threshold
                    if similarity >= self.similarity_threshold:
                        # If target plate is specified, check if it matches
                        if target_plate and plate_text and target_plate.lower() in plate_text.lower():
                            similarity += 0.2  # Boost confidence for plate match
                        
                        # Calculate timestamp in seconds
                        seconds = self._calculate_timestamp_seconds(frame_count, fps)
                        
                        # Save matched frame
                        saved_path = self._save_matched_frame(
                            enhanced_frame, frame_count, bbox, similarity, output_dir, fps
                        )
                        
                        # Create comparison image
                        comparison_path = self._create_comparison_image(
                            query_image, enhanced_frame, bbox, similarity, seconds, output_dir
                        )
                        
                        matches.append((frame_count, similarity, seconds, vehicle_type, plate_text))
                        
                        # Display results (limited to first 2)
                        if self.popup_count < self.max_popups:
                            print(f"\n🚗 VEHICLE FOUND! At {seconds:.1f}s, Confidence: {similarity:.3f}")
                            print(f"   Vehicle Type: {vehicle_type}")
                            if plate_text and plate_text != "NO_PLATE":
                                print(f"   License Plate: {plate_text}")
                            if target_plate and target_plate.lower() in plate_text.lower():
                                print(f"   ✅ TARGET PLATE MATCHED!")
                            
                            print("📸 Displaying results...")
                            self._popup_image(comparison_path, f"VisionSeek - Vehicle Found at {seconds:.1f}s")
                            time.sleep(0.5)
                        else:
                            print(f"\n🚗 VEHICLE FOUND! At {seconds:.1f}s, Confidence: {similarity:.3f} (Stored in found_frames)")
                        
                        self.logger.info(f"VEHICLE FOUND! At {seconds:.1f}s, Type: {vehicle_type}, Plate: {plate_text}, Confidence: {similarity:.3f}")
                
                frame_count += 1
                pbar.update(1)
                
                if frame_count % 100 == 0:
                    self.logger.info(f"Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        
        # Sort matches by confidence (descending)
        matches.sort(key=lambda x: x[1], reverse=True)
        
        return matches
    
    def print_results(self, matches: List[Tuple[int, float, float]], detection_type: str = "person"):
        """
        Print results to console.
        
        Args:
            matches: List of matches from processing
            detection_type: Type of detection performed ("person" or "vehicle")
        """
        print("\n" + "="*60)
        if detection_type == "person":
            print("VISIONSEEK RESULTS - PERSON FOUND")
        else:
            print("VISIONSEEK RESULTS - VEHICLE FOUND")
        print("="*60)
        
        if not matches:
            if detection_type == "person":
                print("No matches found for the query person in the video.")
                print("Try adjusting the similarity threshold or using a different query image.")
            else:
                print("No matches found for the query vehicle in the video.")
                print("Try adjusting the similarity threshold or using a different query image.")
        else:
            if detection_type == "person":
                print(f"Found {len(matches)} instances of the person:")
            else:
                print(f"Found {len(matches)} instances of the vehicle:")
            
            print("-" * 60)
            print(f"{'Time (s)':<12} {'Confidence':<12} {'Status':<10}")
            print("-" * 60)
            
            for frame_num, confidence, seconds in matches:
                status = "HIGH" if confidence > 0.8 else "MEDIUM" if confidence > 0.6 else "LOW"
                print(f"{seconds:<12.1f} {confidence:<12.3f} {status:<10}")
            
            print("-" * 60)
            if detection_type == "person":
                print(f"Person found at {len(matches)} different times in the video.")
            else:
                print(f"Vehicle found at {len(matches)} different times in the video.")
            
            print(f"Highest confidence: {matches[0][1]:.3f}")
            print(f"Average confidence: {sum(m[1] for m in matches) / len(matches):.3f}")
            print(f"Time range: {min(m[2] for m in matches):.1f}s to {max(m[2] for m in matches):.1f}s")
            print()
            print(f"Output images saved to 'found_frames' directory:")
            print(f"- Individual frames (clean, no bounding boxes)")
            print(f"- Side-by-side comparisons (split screen, no green boxes)")
            if self.popup_count > 0:
                print(f"- First {self.popup_count} images automatically displayed!")
            if len(matches) > self.max_popups:
                print(f"- Remaining {len(matches) - self.max_popups} matches stored in found_frames")
        
        print("="*60)


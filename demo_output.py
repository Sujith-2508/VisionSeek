#!/usr/bin/env python3
"""
VisionSeek Output Demonstration

This script demonstrates what VisionSeek's output would look like
when processing video and finding matches for a query image.
"""

import os
import cv2
import numpy as np
from datetime import datetime

def create_sample_output():
    """Create sample output to demonstrate VisionSeek's capabilities."""
    
    print("=" * 80)
    print("VISIONSEEK OUTPUT DEMONSTRATION")
    print("=" * 80)
    
    # Create output directory
    output_dir = "found_frames"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create a sample query image (left side of comparison)
    query_width, query_height = 300, 400
    query_image = np.zeros((query_height, query_width, 3), dtype=np.uint8)
    
    # Add some background to query image
    cv2.rectangle(query_image, (0, 0), (query_width, query_height), (30, 30, 30), -1)
    
    # Simulate a person in query image (simple rectangle)
    person_x, person_y, person_w, person_h = 100, 100, 100, 250
    cv2.rectangle(query_image, (person_x, person_y), 
                 (person_x + person_w, person_y + person_h), (80, 80, 80), -1)
    
    # Add text to query image
    cv2.putText(query_image, "QUERY IMAGE", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(query_image, "Person to Find", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Create sample video frames with different settings
    timestamps = [5.0, 15.0, 25.0, 35.0, 45.0]
    confidences = [0.85, 0.92, 0.78, 0.89, 0.76]
    settings = [
        "Performance Setting",
        "Sports Stadium", 
        "Casual Environment",
        "Formal Event",
        "Outdoor Activity"
    ]
    
    print("\n📹 PROCESSING VIDEO FOOTAGE")
    print("-" * 50)
    print("Input Video: sample_video.mp4")
    print("Query Image: person_to_find.jpg")
    print("Video Properties: 1920x1080, 30 FPS, 2 minutes duration")
    print("Processing: Frame-by-frame enhancement and person detection...")
    
    print("\n🔍 DETECTING PERSON")
    print("-" * 50)
    
    for i, (seconds, confidence, setting) in enumerate(zip(timestamps, confidences, settings)):
        # Create a sample video frame (right side of comparison)
        frame_width, frame_height = 640, 480
        video_frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
        
        # Add background based on setting
        if "Performance" in setting:
            # Dark background with stage lights
            cv2.rectangle(video_frame, (0, 0), (frame_width, frame_height), (20, 20, 40), -1)
            # Add some stage lights
            cv2.circle(video_frame, (100, 100), 30, (100, 100, 150), -1)
            cv2.circle(video_frame, (540, 100), 30, (100, 100, 150), -1)
        elif "Sports" in setting:
            # Bright background with crowd
            cv2.rectangle(video_frame, (0, 0), (frame_width, frame_height), (50, 80, 50), -1)
            # Add crowd effect
            for y in range(0, frame_height, 20):
                cv2.line(video_frame, (0, y), (frame_width, y), (70, 100, 70), 1)
        else:
            # Neutral background
            cv2.rectangle(video_frame, (0, 0), (frame_width, frame_height), (50, 50, 50), -1)
        
        # Simulate the same person in different settings
        person_x, person_y, person_w, person_h = 200, 150, 80, 200
        
        # Change person appearance based on setting
        if "Performance" in setting:
            # Dark clothing for performance
            cv2.rectangle(video_frame, (person_x, person_y), 
                         (person_x + person_w, person_y + person_h), (20, 20, 20), -1)
        elif "Sports" in setting:
            # Bright clothing for sports
            cv2.rectangle(video_frame, (person_x, person_y), 
                         (person_x + person_w, person_y + person_h), (100, 150, 100), -1)
        else:
            # Regular clothing
            cv2.rectangle(video_frame, (person_x, person_y), 
                         (person_x + person_w, person_y + person_h), (100, 100, 100), -1)
        
        # Create side-by-side comparison
        comparison = create_comparison_image(query_image, video_frame, 
                                           (person_x, person_y, person_w, person_h), 
                                           confidence, seconds, setting)
        
        # Save individual frame (CLEAN - no bounding box)
        frame_filename = f"person_found_{seconds:.1f}s_conf_{confidence:.3f}.jpg"
        frame_filepath = os.path.join(output_dir, frame_filename)
        cv2.imwrite(frame_filepath, video_frame)  # Clean frame, no annotations
        
        # Save comparison image (WITH bounding box for popup)
        comp_filename = f"comparison_{seconds:.1f}s_conf_{confidence:.3f}.jpg"
        comp_filepath = os.path.join(output_dir, comp_filename)
        cv2.imwrite(comp_filepath, comparison)
        
        # Print match information
        status = "HIGH" if confidence > 0.8 else "MEDIUM" if confidence > 0.6 else "LOW"
        print(f"✓ PERSON FOUND {i+1}: At {seconds:.1f}s | Confidence {confidence:.3f} | {status} | {setting}")
        print(f"  📸 POPUP: Split-screen comparison displayed automatically!")
    
    print("\n📊 FINAL RESULTS")
    print("-" * 50)
    print("VISIONSEEK RESULTS - PERSON FOUND")
    print("=" * 60)
    print(f"{'Time (s)':<12} {'Confidence':<12} {'Status':<10} {'Setting':<20}")
    print("-" * 60)
    
    for seconds, confidence, setting in zip(timestamps, confidences, settings):
        status = "HIGH" if confidence > 0.8 else "MEDIUM" if confidence > 0.6 else "LOW"
        print(f"{seconds:<12.1f} {confidence:<12.3f} {status:<10} {setting:<20}")
    
    print("-" * 60)
    print(f"Person found at {len(timestamps)} different times in the video.")
    print(f"Highest confidence: {max(confidences):.3f}")
    print(f"Average confidence: {sum(confidences)/len(confidences):.3f}")
    print(f"Time range: {min(timestamps):.1f}s to {max(timestamps):.1f}s")
    print("=" * 60)
    
    print(f"\n💾 OUTPUT FILES")
    print("-" * 50)
    print(f"Images saved to: {output_dir}/")
    print("Individual frames (CLEAN - no bounding boxes):")
    for i, (seconds, confidence) in enumerate(zip(timestamps, confidences)):
        filename = f"person_found_{seconds:.1f}s_conf_{confidence:.3f}.jpg"
        print(f"  {i+1}. {filename}")
    
    print("\nSide-by-side comparisons (WITH bounding boxes for popup):")
    for i, (seconds, confidence) in enumerate(zip(timestamps, confidences)):
        filename = f"comparison_{seconds:.1f}s_conf_{confidence:.3f}.jpg"
        print(f"  {i+1}. {filename}")
    
    print(f"\n📁 LOG FILE")
    print("-" * 50)
    print("visionseek.log created with detailed processing information")
    
    return output_dir

def create_comparison_image(query_image, video_frame, bbox, confidence, seconds, setting):
    """Create a side-by-side comparison image."""
    
    # Resize both images to same height for comparison
    target_height = 400
    query_h, query_w = query_image.shape[:2]
    frame_h, frame_w = video_frame.shape[:2]
    
    # Calculate new widths maintaining aspect ratio
    query_new_w = int((target_height / query_h) * query_w)
    frame_new_w = int((target_height / frame_h) * frame_w)
    
    # Resize images
    query_resized = cv2.resize(query_image, (query_new_w, target_height))
    frame_resized = cv2.resize(video_frame, (frame_new_w, target_height))
    
    # Scale bounding box to resized frame
    x, y, w, h = bbox
    scale_x = frame_new_w / frame_w
    scale_y = target_height / frame_h
    x_scaled = int(x * scale_x)
    y_scaled = int(y * scale_y)
    w_scaled = int(w * scale_x)
    h_scaled = int(h * scale_y)
    
    # Draw bounding box on resized frame
    cv2.rectangle(frame_resized, (x_scaled, y_scaled), 
                 (x_scaled + w_scaled, y_scaled + h_scaled), (0, 255, 0), 3)
    
    # Create side-by-side comparison
    comparison_width = query_new_w + frame_new_w
    comparison = np.zeros((target_height, comparison_width, 3), dtype=np.uint8)
    
    # Place query image on left
    comparison[:, :query_new_w] = query_resized
    
    # Place matched frame on right
    comparison[:, query_new_w:] = frame_resized
    
    # Add labels
    cv2.putText(comparison, "QUERY IMAGE", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(comparison, f"FOUND AT {seconds:.1f}s", (query_new_w + 10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Add confidence score
    cv2.putText(comparison, f"Confidence: {confidence:.3f}", (query_new_w + 10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Add "PERSON FOUND" indicator
    cv2.putText(comparison, "PERSON FOUND", (query_new_w + 10, 90), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Add setting information
    cv2.putText(comparison, f"Setting: {setting}", (query_new_w + 10, 120), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return comparison

def show_processing_steps():
    """Show the processing steps that VisionSeek performs."""
    
    print("\n" + "=" * 80)
    print("VISIONSEEK PROCESSING PIPELINE")
    print("=" * 80)
    
    steps = [
        ("1. VIDEO ENHANCEMENT", [
            "• Noise reduction using bilateral filter",
            "• Sharpening with unsharp mask technique", 
            "• Contrast adjustment using CLAHE",
            "• Applied to each frame for better detection"
        ]),
        ("2. OBJECT DETECTION", [
            "• Detect people in each enhanced frame",
            "• Use HOG descriptor or YOLO model",
            "• Extract bounding boxes for detected persons",
            "• Filter by confidence threshold"
        ]),
        ("3. FEATURE EXTRACTION", [
            "• Extract features from query image using ResNet50",
            "• Extract features from each detected person",
            "• Generate normalized feature vectors",
            "• Prepare for similarity comparison"
        ]),
        ("4. SIMILARITY MATCHING", [
            "• Compare query features with detected persons",
            "• Use cosine similarity for matching",
            "• Apply similarity threshold filtering",
            "• Rank matches by confidence score"
        ]),
        ("5. OUTPUT GENERATION", [
            "• Save individual frames (clean, no bounding boxes)",
            "• Create side-by-side comparisons (with bounding boxes)",
            "• Display timestamps in seconds",
            "• AUTO-POPUP split-screen comparisons when found!"
        ])
    ]
    
    for step_title, step_details in steps:
        print(f"\n{step_title}")
        print("-" * 40)
        for detail in step_details:
            print(f"  {detail}")

def main():
    """Main demonstration function."""
    
    print("🎯 VISIONSEEK - Computer Vision Person Re-identification")
    print("=" * 80)
    print("This demonstration shows what VisionSeek's output looks like")
    print("when processing video footage to find a specific person.")
    print("Output format: Side-by-side comparisons with timestamps in seconds")
    print("NEW: Automatic popup of split-screen comparisons!")
    print()
    
    # Create sample output
    output_dir = create_sample_output()
    
    # Show processing steps
    show_processing_steps()
    
    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)
    print("To use VisionSeek with your own video and image:")
    print("python VisionSeek.py --video_path <video_file> --image_path <image_file>")
    print()
    print("Sample output files have been created in the 'found_frames' directory:")
    print("- Individual frames (clean, no bounding boxes)")
    print("- Side-by-side comparisons (with bounding boxes for popup)")
    print("- All timestamps shown in seconds (not frame numbers)")
    print("- Automatic popup of split-screen comparisons when person found!")
    print()
    print("To disable auto-popup:")
    print("python VisionSeek.py --video_path <video> --image_path <image> --no-popup")

if __name__ == "__main__":
    main()

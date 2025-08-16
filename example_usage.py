#!/usr/bin/env python3
"""
Example usage script for VisionSeek with enhanced features.

This script demonstrates:
1. Person detection with enhanced video quality
2. Vehicle detection with license plate recognition
3. Split screen comparison (no green boxes)
4. Limited popup display (first 2 matches only)
"""

import os
import sys
from VisionSeek import VisionSeek

def example_person_detection():
    """Example of person detection with enhanced video quality."""
    print("="*60)
    print("EXAMPLE 1: PERSON DETECTION")
    print("="*60)
    
    # Initialize VisionSeek with high enhancement
    visionseek = VisionSeek(
        similarity_threshold=0.7,
        confidence_threshold=0.5,
        auto_popup=True
    )
    
    # Set high enhancement level for better detection
    visionseek.video_enhancer.set_enhancement_level("high")
    
    # Example paths (replace with your actual paths)
    video_path = "sample_video.mp4"  # Replace with your video path
    person_image = "person_query.jpg"  # Replace with your person image
    
    if not os.path.exists(video_path) or not os.path.exists(person_image):
        print(f"Example files not found. Please provide valid paths for:")
        print(f"  Video: {video_path}")
        print(f"  Person image: {person_image}")
        return
    
    print(f"Processing video: {video_path}")
    print(f"Query person: {person_image}")
    print("Features:")
    print("- Enhanced video quality for better detection")
    print("- Split screen comparison (no green boxes)")
    print("- First 2 matches will popup, others stored in found_frames")
    print()
    
    # Process video for person detection
    matches = visionseek.process_video(video_path, person_image, "person")
    
    # Print results
    visionseek.print_results(matches, "person")

def example_vehicle_detection():
    """Example of vehicle detection with license plate recognition."""
    print("\n" + "="*60)
    print("EXAMPLE 2: VEHICLE DETECTION")
    print("="*60)
    
    # Initialize VisionSeek
    visionseek = VisionSeek(
        similarity_threshold=0.6,  # Lower threshold for vehicles
        confidence_threshold=0.4,
        auto_popup=True
    )
    
    # Set medium enhancement level
    visionseek.video_enhancer.set_enhancement_level("medium")
    
    # Example paths (replace with your actual paths)
    video_path = "traffic_video.mp4"  # Replace with your video path
    vehicle_image = "car_query.jpg"   # Replace with your vehicle image
    target_plate = "ABC123"           # Replace with target license plate
    
    if not os.path.exists(video_path) or not os.path.exists(vehicle_image):
        print(f"Example files not found. Please provide valid paths for:")
        print(f"  Video: {video_path}")
        print(f"  Vehicle image: {vehicle_image}")
        return
    
    print(f"Processing video: {video_path}")
    print(f"Query vehicle: {vehicle_image}")
    print(f"Target license plate: {target_plate}")
    print("Features:")
    print("- Vehicle detection with license plate recognition")
    print("- Enhanced video quality for better detection")
    print("- Split screen comparison (no green boxes)")
    print("- First 2 matches will popup, others stored in found_frames")
    print()
    
    # Process video for vehicle detection with license plate matching
    matches = visionseek.process_vehicle_video(video_path, vehicle_image, target_plate)
    
    # Print results
    visionseek.print_results(matches, "vehicle")

def example_enhancement_comparison():
    """Example showing different enhancement levels."""
    print("\n" + "="*60)
    print("EXAMPLE 3: ENHANCEMENT LEVEL COMPARISON")
    print("="*60)
    
    # Example paths
    video_path = "low_quality_video.mp4"  # Replace with your video path
    query_image = "query.jpg"             # Replace with your query image
    
    if not os.path.exists(video_path) or not os.path.exists(query_image):
        print(f"Example files not found. Please provide valid paths for:")
        print(f"  Video: {video_path}")
        print(f"  Query image: {query_image}")
        return
    
    enhancement_levels = ["low", "medium", "high"]
    
    for level in enhancement_levels:
        print(f"\n--- Testing {level.upper()} enhancement level ---")
        
        # Initialize VisionSeek with specific enhancement level
        visionseek = VisionSeek(
            similarity_threshold=0.7,
            confidence_threshold=0.5,
            auto_popup=False  # Disable popup for comparison
        )
        
        # Set enhancement level
        visionseek.video_enhancer.set_enhancement_level(level)
        
        print(f"Processing with {level} enhancement...")
        
        # Process video (limited to first 100 frames for comparison)
        matches = visionseek.process_video(video_path, query_image, "person")
        
        print(f"Found {len(matches)} matches with {level} enhancement")
        if matches:
            print(f"Best confidence: {matches[0][1]:.3f}")

def example_programmatic_usage():
    """Example showing how to use VisionSeek programmatically."""
    print("\n" + "="*60)
    print("EXAMPLE 4: PROGRAMMATIC USAGE")
    print("="*60)
    
    # Example paths
    video_path = "your_video.mp4"      # Replace with your video path
    person_image = "person.jpg"        # Replace with your person image
    vehicle_image = "car.jpg"          # Replace with your vehicle image
    
    if not all(os.path.exists(f) for f in [video_path, person_image, vehicle_image]):
        print("Please provide valid file paths for the example")
        return
    
    print("Demonstrating programmatic usage of VisionSeek:")
    print()
    
    # 1. Basic person detection
    print("1. Basic Person Detection:")
    visionseek = VisionSeek(similarity_threshold=0.7, auto_popup=False)
    matches = visionseek.process_video(video_path, person_image, "person")
    print(f"   Found {len(matches)} person matches")
    print()
    
    # 2. Vehicle detection with license plate
    print("2. Vehicle Detection with License Plate:")
    visionseek = VisionSeek(similarity_threshold=0.6, auto_popup=False)
    matches = visionseek.process_vehicle_video(video_path, vehicle_image, "ABC123")
    print(f"   Found {len(matches)} vehicle matches")
    print()
    
    # 3. High enhancement for low-quality video
    print("3. High Enhancement for Low-Quality Video:")
    visionseek = VisionSeek(similarity_threshold=0.7, auto_popup=False)
    visionseek.video_enhancer.set_enhancement_level("high")
    matches = visionseek.process_video(video_path, person_image, "person")
    print(f"   Found {len(matches)} matches with high enhancement")
    print()
    
    # 4. Custom configuration
    print("4. Custom Configuration:")
    visionseek = VisionSeek(
        similarity_threshold=0.8,      # High similarity threshold
        confidence_threshold=0.6,      # High confidence threshold
        auto_popup=True               # Enable popups
    )
    visionseek.video_enhancer.set_enhancement_level("medium")
    matches = visionseek.process_video(video_path, person_image, "person")
    print(f"   Found {len(matches)} high-confidence matches")

def main():
    """Main function to run examples."""
    print("VISIONSEEK - Enhanced Video Processing Examples")
    print("="*60)
    print("This script demonstrates the enhanced features:")
    print("1. No green bounding boxes - clean split screen comparison")
    print("2. Limited popup display (first 2 matches only)")
    print("3. Enhanced video quality for better detection")
    print("4. Vehicle detection with license plate recognition")
    print("5. All additional matches stored in found_frames directory")
    print()
    
    # Check if example files exist
    example_files = [
        "sample_video.mp4",
        "person_query.jpg", 
        "traffic_video.mp4",
        "car_query.jpg",
        "low_quality_video.mp4",
        "query.jpg"
    ]
    
    missing_files = [f for f in example_files if not os.path.exists(f)]
    
    if missing_files:
        print("⚠️  Some example files are missing:")
        for f in missing_files:
            print(f"   - {f}")
        print("\nPlease provide your own video and image files to test the features.")
        print("You can modify the paths in this script or use the programmatic interface:")
        print()
        print("Programmatic usage examples:")
        print("  # Person detection")
        print("  visionseek = VisionSeek(similarity_threshold=0.7, auto_popup=True)")
        print("  visionseek.video_enhancer.set_enhancement_level('high')")
        print("  matches = visionseek.process_video('video.mp4', 'person.jpg', 'person')")
        print()
        print("  # Vehicle detection")
        print("  visionseek = VisionSeek(similarity_threshold=0.6, auto_popup=True)")
        print("  matches = visionseek.process_vehicle_video('traffic.mp4', 'car.jpg', 'ABC123')")
        print()
        print("  # Print results")
        print("  visionseek.print_results(matches, 'person')")
        return
    
    # Run examples
    try:
        example_person_detection()
        example_vehicle_detection()
        example_enhancement_comparison()
        example_programmatic_usage()
        
        print("\n" + "="*60)
        print("EXAMPLES COMPLETED")
        print("="*60)
        print("Check the 'found_frames' directory for saved results.")
        print("The system automatically:")
        print("- Enhances video quality for better detection")
        print("- Shows split screen comparisons (no green boxes)")
        print("- Displays first 2 matches as popups")
        print("- Stores all additional matches in found_frames")
        
    except KeyboardInterrupt:
        print("\nExamples interrupted by user")
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


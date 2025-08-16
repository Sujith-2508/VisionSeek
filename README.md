# VisionSeek - Enhanced Video Processing & Object Detection

A powerful computer vision application for video enhancement and person/object re-identification with advanced features.

## 🚀 New Enhanced Features

### ✨ Clean Split Screen Display
- **No green bounding boxes** - Clean, professional split screen comparisons
- Side-by-side view showing query image and found matches
- Professional appearance without cluttered annotations

### 📸 Smart Popup Management
- **Limited to first 2 matches** - Prevents overwhelming popup windows
- Automatic display of initial findings for immediate feedback
- All additional matches stored in `found_frames` directory for later review

### 🎯 Enhanced Video Quality
- **Advanced video enhancement** for better detection accuracy
- Multiple enhancement levels: `low`, `medium`, `high`
- Improved noise reduction, sharpening, and contrast adjustment
- Better person detection in low-quality videos

### 🚗 Vehicle Detection & License Plate Recognition
- **Vehicle detection** with support for cars, trucks, buses, motorcycles
- **License plate recognition** with text extraction capabilities
- **Combined vehicle + plate matching** for precise identification
- Enhanced accuracy for traffic monitoring and vehicle tracking

## 🎯 Key Features

- **Person Re-identification**: Find specific people in video footage
- **Vehicle Detection**: Detect and track vehicles with license plates
- **Video Enhancement**: Improve video quality for better detection
- **Split Screen Comparison**: Clean side-by-side results display
- **Smart Storage**: Automatic organization of found matches
- **Multiple Enhancement Levels**: Adapt to different video qualities

## 📋 Requirements

```bash
pip install -r requirements.txt
```

### Core Dependencies
- OpenCV 4.x
- PyTorch
- NumPy
- scikit-learn
- tqdm
- PIL (Pillow)

## 🚀 Quick Start

### Basic Person Detection
```python
from VisionSeek import VisionSeek

# Initialize VisionSeek
visionseek = VisionSeek(
    similarity_threshold=0.7,
    confidence_threshold=0.5,
    auto_popup=True
)

# Process video for person detection
matches = visionseek.process_video("video.mp4", "person.jpg", "person")

# Print results
visionseek.print_results(matches, "person")
```

### Vehicle Detection with License Plate
```python
from VisionSeek import VisionSeek

# Initialize VisionSeek for vehicle detection
visionseek = VisionSeek(
    similarity_threshold=0.6,
    confidence_threshold=0.4,
    auto_popup=True
)

# Process video for vehicle detection with license plate matching
matches = visionseek.process_vehicle_video("traffic.mp4", "car.jpg", "ABC123")

# Print results
visionseek.print_results(matches, "vehicle")
```

### High Enhancement for Low-Quality Videos
```python
from VisionSeek import VisionSeek

# Initialize with high enhancement
visionseek = VisionSeek(similarity_threshold=0.7, auto_popup=True)
visionseek.video_enhancer.set_enhancement_level("high")

# Process video
matches = visionseek.process_video("low_quality_video.mp4", "person.jpg", "person")
visionseek.print_results(matches, "person")
```

## 📁 Output Structure

```
found_frames/
├── person_found_15.2s_conf_0.856.jpg          # Clean frame (no bounding box)
├── comparison_15.2s_conf_0.856.jpg            # Split screen comparison
├── person_found_45.8s_conf_0.792.jpg
├── comparison_45.8s_conf_0.792.jpg
└── ... (additional matches)
```

## 🔧 Programmatic Usage

### Initialization Options

```python
from VisionSeek import VisionSeek

# Basic initialization
visionseek = VisionSeek()

# Custom configuration
visionseek = VisionSeek(
    similarity_threshold=0.8,      # High similarity threshold
    confidence_threshold=0.6,      # High confidence threshold
    auto_popup=False              # Disable automatic popups
)

# Set enhancement level
visionseek.video_enhancer.set_enhancement_level("high")  # low, medium, high
```

### Person Detection

```python
# Basic person detection
matches = visionseek.process_video("video.mp4", "person.jpg", "person")

# Custom similarity threshold
visionseek.similarity_threshold = 0.8
matches = visionseek.process_video("video.mp4", "person.jpg", "person")

# Process with specific enhancement level
visionseek.video_enhancer.set_enhancement_level("high")
matches = visionseek.process_video("low_quality_video.mp4", "person.jpg", "person")
```

### Vehicle Detection

```python
# Basic vehicle detection
matches = visionseek.process_video("traffic.mp4", "car.jpg", "vehicle")

# Vehicle detection with license plate matching
matches = visionseek.process_vehicle_video("traffic.mp4", "car.jpg", "ABC123")

# Vehicle detection without popups
visionseek.auto_popup = False
matches = visionseek.process_vehicle_video("traffic.mp4", "car.jpg", "ABC123")
```

### Results Processing

```python
# Print formatted results
visionseek.print_results(matches, "person")

# Access individual matches
for frame_num, confidence, seconds in matches:
    print(f"Frame {frame_num}: {confidence:.3f} confidence at {seconds:.1f}s")

# Get statistics
if matches:
    highest_confidence = matches[0][1]
    average_confidence = sum(m[1] for m in matches) / len(matches)
    print(f"Highest confidence: {highest_confidence:.3f}")
    print(f"Average confidence: {average_confidence:.3f}")
```

## 🎯 Detection Types

### Person Detection
- **Enhanced accuracy** with video quality improvement
- **Clean split screen** comparisons without green boxes
- **Smart popup management** (first 2 matches only)
- **Automatic storage** of all additional matches

### Vehicle Detection
- **Multiple vehicle types**: cars, trucks, buses, motorcycles
- **License plate recognition** with text extraction
- **Combined matching** for vehicle + plate identification
- **Enhanced processing** for traffic monitoring

## 🔍 Enhancement Levels

### Low Enhancement
- Fast processing
- Basic noise reduction
- Suitable for high-quality videos

### Medium Enhancement (Default)
- Balanced performance
- Good noise reduction and sharpening
- Suitable for most videos

### High Enhancement
- Maximum quality improvement
- Advanced noise reduction and edge enhancement
- Best for low-quality or noisy videos

## 📊 Results Format

### Person Detection Results
```
VISIONSEEK RESULTS - PERSON FOUND
============================================================
Found 3 instances of the person:
------------------------------------------------------------
Time (s)     Confidence   Status    
------------------------------------------------------------
15.2         0.856        HIGH      
45.8         0.792        HIGH      
78.4         0.634        MEDIUM    
------------------------------------------------------------
Person found at 3 different times in the video.
Highest confidence: 0.856
Average confidence: 0.761
Time range: 15.2s to 78.4s
```

### Vehicle Detection Results
```
VISIONSEEK RESULTS - VEHICLE FOUND
============================================================
Found 2 instances of the vehicle:
------------------------------------------------------------
Time (s)     Confidence   Status    
------------------------------------------------------------
12.5         0.823        HIGH      
34.7         0.745        HIGH      
------------------------------------------------------------
Vehicle found at 2 different times in the video.
Highest confidence: 0.823
Average confidence: 0.784
Time range: 12.5s to 34.7s
```

## 🛠️ Technical Details

### Video Enhancement Pipeline
1. **Noise Reduction**: Bilateral filtering with adaptive parameters
2. **Sharpening**: Unsharp mask technique for edge enhancement
3. **Contrast Adjustment**: CLAHE for improved visibility
4. **Edge Enhancement**: Additional processing for better detection

### Object Detection
- **YOLO-based detection** for people and vehicles
- **Cascade classifiers** for license plate detection
- **Contour-based fallback** for plate recognition
- **Multi-stage processing** for improved accuracy

### Re-identification
- **Deep learning features** using pre-trained models
- **Cosine similarity** for matching
- **Adaptive thresholds** for different detection types
- **Confidence scoring** for result ranking

## 🚨 Important Notes

1. **First 2 matches popup automatically** - Others are stored in `found_frames`
2. **No green bounding boxes** - Clean split screen comparisons only
3. **Enhanced video quality** - Better detection in low-quality videos
4. **License plate recognition** - Basic OCR-like text extraction
5. **Multiple enhancement levels** - Choose based on video quality

## 🔧 Troubleshooting

### Common Issues
- **No matches found**: Try lowering similarity threshold or using high enhancement
- **Slow processing**: Use low enhancement level for faster processing
- **Poor detection**: Use high enhancement for low-quality videos
- **Missing popups**: Check if auto_popup is enabled and popup count limit

### Performance Tips
- Use `low` enhancement for high-quality videos
- Use `high` enhancement for noisy or low-quality videos
- Adjust similarity threshold based on detection needs
- Disable popups with `auto_popup=False` for batch processing

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

For support and questions, please open an issue on the GitHub repository.

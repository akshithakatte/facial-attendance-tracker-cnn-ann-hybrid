# Face Recognition Attendance System

A real-time face recognition system built with Streamlit, TensorFlow, and OpenCV that can recognize faces and mark attendance automatically.

## Features

- Real-time face detection using OpenCV's Haar Cascade
- Face embedding extraction using MobileNetV2
- ANN-based face recognition model
- Simple and intuitive Streamlit web interface
- Automatic attendance tracking with timestamps
- Support for multiple person recognition

## Prerequisites

- Python 3.7 or higher
- pip (Python package manager)
- Webcam access

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ann_3
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```bash
   streamlit run app.py
   ```

2. Open your web browser and navigate to the local URL shown in the terminal (usually `http://localhost:8501`)

3. Use the sidebar to:
   - Register new faces
   - Start/stop face recognition
   - View attendance records

## How It Works

1. **Face Detection**: Uses OpenCV's Haar Cascade classifier to detect faces in real-time from the webcam feed.
2. **Feature Extraction**: Extracts 1280-dimensional feature vectors using MobileNetV2's convolutional base.
3. **Recognition**: Uses an Artificial Neural Network (ANN) to classify faces based on the extracted features.
4. **Attendance Tracking**: Records recognized faces with timestamps in an attendance log.

## Project Structure

- `app.py`: Main application file containing the Streamlit interface and core logic
- `requirements.txt`: List of Python dependencies
- `README.md`: This file

## Dependencies

- streamlit
- opencv-python
- tensorflow
- numpy
- pandas
- Pillow

## Notes

- For best results, ensure good lighting conditions when registering or recognizing faces.
- The system works best with frontal face images.
- You may need to adjust the face detection parameters in `app.py` based on your camera and environment.

## License

This project is open source and available under the MIT License.

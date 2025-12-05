# Human Micro-Expression Translator for Animals

AI-Based Real-Time Emotion Detection & Translation System

## Overview

This project detects human micro-expressions from webcam/image input and translates them into animal-friendly cues such as LED signals, tones, or vibration patterns. The system uses computer vision, facial landmark tracking, and emotion classification to create a bridge between human emotional expressions and animal-understandable signals.

## Project Structure

```
/
├── app.py                              # Main Streamlit application
├── main.py                             # Entry point/launcher
├── models/
│   ├── __init__.py
│   └── expression_classifier.py        # Emotion classification model
├── modules/
│   ├── __init__.py
│   ├── micro_expression_detector.py    # Facial landmark & micro-expression detection
│   └── animal_translator.py            # Emotion-to-cue translation engine
├── utils/
│   ├── __init__.py
│   ├── preprocess.py                   # Image preprocessing utilities
│   └── video_utils.py                  # Video capture & display utilities
└── .streamlit/
    └── config.toml                     # Streamlit configuration
```

## Key Features

1. **Micro-Expression Detection**: Uses MediaPipe Face Mesh for real-time facial landmark tracking and motion analysis
2. **Emotion Classification**: Classifies emotions into 5 categories - Happiness, Fear, Anger, Surprise, Disgust (plus Neutral)
3. **Animal Translation Engine**: Species-specific cue mappings for Dog, Cat, and Horse
4. **Interactive Dashboard**: Real-time video feed, emotion probability charts, and cue visualization
5. **Demo Mode**: Works without camera using simulated data for testing

## Supported Animals & Cue Mappings

### Dog
- Happy → Soft tone (440Hz)
- Fear → Blue LED
- Anger → Low-frequency beep (200Hz)

### Cat
- Happy → Slow vibration
- Fear → Blinking blue LED
- Anger → Short vibration pulses

### Horse
- Happy → Green LED
- Fear → Vibration alert
- Anger → Red LED

## Running the Application

The application runs on port 5000 via Streamlit:
```bash
streamlit run app.py --server.port 5000
```

## Dependencies

- streamlit
- opencv-python-headless
- mediapipe
- tensorflow
- numpy
- pandas
- matplotlib
- plotly
- pillow

## Recent Changes

- December 5, 2025: Initial implementation with all core modules
  - Created micro-expression detection using MediaPipe
  - Implemented rule-based emotion classifier
  - Built animal translator with species-specific cue mappings
  - Created Streamlit dashboard with real-time visualization

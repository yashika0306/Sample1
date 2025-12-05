"""
Human Micro-Expression Translator for Animals
AI-Based Real-Time Emotion Detection & Translation

This is the main entry point for the application.
Run this file to start the micro-expression detection and translation system.
"""

import os
import sys


def check_dependencies():
    """Check if all required dependencies are installed."""
    required_packages = [
        'streamlit',
        'cv2',
        'mediapipe',
        'numpy',
        'pandas',
        'plotly',
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            else:
                __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"Missing required packages: {', '.join(missing)}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    
    return True


def main():
    """Main entry point for the application."""
    print("=" * 60)
    print("Human Micro-Expression Translator for Animals")
    print("AI-Based Real-Time Emotion Detection & Translation")
    print("=" * 60)
    
    if not check_dependencies():
        sys.exit(1)
    
    print("\nStarting Streamlit application...")
    print("The web interface will open in your browser.\n")
    
    os.system("streamlit run app.py --server.port 5000")


if __name__ == "__main__":
    main()

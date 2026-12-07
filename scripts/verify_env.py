"""
verify_env.py — Step 1 Verification Script
Checks that Python 3.10 and all free, Intel-Mac-compatible ML/Web packages
are installed and working on CPU.
"""

import sys
import platform


def check_environment():
    # 1. Verify Python version and CPU architecture
    print(f"Python Version : {sys.version.split()[0]}")
    print(f"Architecture   : {platform.machine()}")  # Should be 'x86_64' on Intel Mac

    # 2. Test Web & Database dependencies
    import fastapi
    import uvicorn
    import mysql.connector
    print(f"FastAPI        : {fastapi.__version__}")
    print(f"Uvicorn        : {uvicorn.__version__}")
    print(f"MySQL Connector: {mysql.connector.__version__}")

    # 3. Test Computer Vision & Deep Learning dependencies
    import torch
    import cv2
    import mediapipe as mp
    from ultralytics import YOLO
    import onnxruntime as ort

    print(f"PyTorch        : {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    print(f"OpenCV         : {cv2.__version__}")
    print(f"MediaPipe      : {mp.__version__}")
    print(f"ONNX Runtime   : {ort.__version__}")

    # 4. Test Classical ML dependencies
    import sklearn
    import pandas as pd
    import numpy as np
    print(f"scikit-learn   : {sklearn.__version__}")
    print(f"Pandas         : {pd.__version__}")
    print(f"NumPy          : {np.__version__}")

    print("\nAll dependencies imported successfully! Ready for Step 2.")


if __name__ == "__main__":
    check_environment()

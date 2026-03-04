# 1. Build the isolated environment
```
    python -m venv venv
```
# 2. Install only the required CPU-native libraries
```
    .\venv\Scripts\pip.exe install -r requirements.txt
```
# 3. Verify all library versions and dependencies
```
    .\venv\Scripts\python.exe -c "import cv2; import mediapipe; import onnxruntime; import numpy; 
    from dotenv import load_dotenv; import requests; print('--- LIBRARIES OK ---'); print(f'OpenCV: {cv2.__version__}'); print(f'MediaPipe: {mediapipe.__version__}'); print(f'ONNX Runtime: {onnxruntime.__version__}'); print(f'NumPy: {numpy.__version__}')"
```

# 4. Verify Attendance Logic and Database Connection
```
    .\venv\Scripts\python.exe -c "from core.attendance import AttendanceManager; a = AttendanceManager(); print('--- LOGIC OK ---'); print('can_record Unknown:', a.can_record('Unknown')); print('can_record John:', a.can_record('John'))"
```
# 5. Download the 92MB FaceNet512 ONNX model
```
    .\venv\Scripts\python.exe scripts\download_model.py
```
# 6. Verify Model Tensors (Input should be 1x160x160x3)

```
    .\venv\Scripts\python.exe -c "import onnxruntime as ort; s = ort.InferenceSession('models/facenet512.onnx', providers=['CPUExecutionProvider']); inp = s.get_inputs()[0]; out = s.get_outputs()[0]; print('--- MODEL OK ---'); print(f'Input:  {inp.name} | Shape: {inp.shape}'); print(f'Output: {out.name} | Shape: {out.shape}')"
```
# 7. Launch the main application
```
    .\venv\Scripts\python.exe main.py
```
FROM python:3.11-slim AS conversion
WORKDIR /app
RUN pip install --no-cache-dir tensorflow-cpu==2.20.0 keras==3.13.2
COPY models/gesture_cnn.keras models/gesture_cnn.keras
COPY convert.py .
RUN TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 python convert.py
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py predict.py index.html ./
COPY models/labels.json models/hand_landmarker.task models/landmark_model.joblib ./models/
COPY --from=conversion /app/models/gesture_cnn.tflite ./models/
CMD ["sh","-c","python app.py"]

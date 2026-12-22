FROM python:3.11-slim
WORKDIR /study
RUN apt-get update && apt-get install -y --no-install-recommends make curl git libxrender1 libgl1 libglu1-mesa libxft2 libxrandr2 libxcursor1 libxi6 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-tracking.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 && pip install --no-cache-dir -r requirements.txt -r requirements-tracking.txt
COPY . .
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CMD ["make", "verify"]

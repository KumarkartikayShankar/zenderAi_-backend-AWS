# Lambda base image (Python 3.11)
FROM public.ecr.aws/lambda/python:3.11

# Install system dependencies for ML packages
RUN yum update -y && \
    yum install -y \
    gcc gcc-c++ \
    cmake make \
    glib2 \
    mesa-libGL \
    libXrender \
    libXext \
    libSM \
    libffi-devel \
    openssl-devel \
    && yum clean all && rm -rf /var/cache/yum

# Set working directory
WORKDIR ${LAMBDA_TASK_ROOT}

# Copy requirements and install in stages to avoid memory issues
COPY requirements.txt .

# Upgrade pip and install build tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install packages in stages (most stable versions for Docker)
RUN pip install --no-cache-dir \
    fastapi==0.115.10 \
    uvicorn==0.34.0 \
    python-multipart==0.0.20 \
    requests==2.32.3 \
    mangum==0.19.0 \
    boto3==1.34.162

# Install numpy first (required by other packages)
RUN pip install --no-cache-dir numpy==1.26.4

# Install torch with CPU-only wheels
RUN pip install --no-cache-dir \
    torch==2.3.1 \
    torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining ML packages with compatible versions
RUN pip install --no-cache-dir \
    pillow==10.4.0 \
    opencv-python-headless==4.10.0.84 \
    sentence-transformers==2.7.0 \
    faiss-cpu==1.7.4 \
    easyocr==1.7.2

# Bake EasyOCR models into the image
ENV HOME=${LAMBDA_TASK_ROOT}
RUN python -c "import easyocr; easyocr.Reader(['en'], download_enabled=True)" && \
    echo "EasyOCR models downloaded successfully"

# Copy your source code (keeping src/ structure)
COPY src/ ./src/

# Ensure src is a proper Python package
RUN touch src/__init__.py

# Your handler in src/app.py
CMD ["src.app.handler"]

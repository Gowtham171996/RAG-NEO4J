# Dockerfile
# Use a stable NVIDIA CUDA Runtime base image (e.g., Ubuntu with CUDA)
# This provides the necessary drivers and runtime environment for GPU operations.
FROM nvidia/cuda:12.2.2-runtime-ubuntu22.04

# Set Python 3.11 as the desired environment
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHON_VERSION=3.11

# Install Python 3.11, pip, and required system libraries
RUN apt-get update && \
    apt-get install -y --no-install-recommends software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa -y && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-distutils \
    python3-dev \
    curl \
    build-essential \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as the default and install pip
RUN ln -s /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python && \
    curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

# Set the working directory inside the container
WORKDIR /app

# Install uv (Dependency Mgmt: UV + TOML)
RUN pip install uv
RUN uv venv

# Copy requirements file and install dependencies
COPY requirements.txt .
RUN uv pip install -r requirements.txt

# Copy all local files into the container's /app directory
COPY . .

# Set a non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser
USER appuser

# Default command (overridden in docker-compose)
CMD ["python", "kg_builder.py"]
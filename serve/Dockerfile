# Flight 3 image: the DrivAerNet Cd surrogate API.
#
# Build from the REPO ROOT (the app imports CdGraphNet from
# flight2/train_gnn.py, so the trainer file is part of the image):
#   docker build -t drivaernet-surrogate -f serve/Dockerfile .
# Run:
#   docker run -p 7860:7860 drivaernet-surrogate
# Then http://localhost:7860/docs is the interactive API page.
# Port 7860 is the Hugging Face Spaces default (see README.md).

FROM python:3.12-slim

WORKDIR /app

# Dependencies first, so the layer caches across code changes.
COPY serve/requirements.txt /app/serve/requirements.txt
RUN pip install --no-cache-dir -r /app/serve/requirements.txt

# The model definition lives in the trainer; the app imports it.
COPY flight2/train_gnn.py /app/flight2/train_gnn.py
COPY serve/ /app/serve/

WORKDIR /app/serve
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]

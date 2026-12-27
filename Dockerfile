FROM python:3.12-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY requirements.txt .
RUN pip install -r requirements.txt

# Keep the model in the image, so a container starts without downloading it.
RUN python -c "import open_clip; open_clip.create_model_from_pretrained('hf-hub:Marqo/marqo-fashionSigLIP')"

COPY entrypoint.sh embed_index.py search.py server.py ./
ENV DATA_DIR=/data PORT=8000
EXPOSE 8000
ENTRYPOINT ["sh", "/app/entrypoint.sh"]
CMD ["serve"]

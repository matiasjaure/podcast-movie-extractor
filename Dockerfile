FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the Whisper model into the image so a cold start doesn't download it.
ARG WHISPER_MODEL=large-v3-turbo
ENV HF_HOME=/models WHISPER_MODEL=${WHISPER_MODEL} PORT=5000
RUN python -c "import os; from faster_whisper import WhisperModel; WhisperModel(os.environ['WHISPER_MODEL'], device='cpu', compute_type='int8')"
# Voice separation models: same files as SEGMENTATION and VOICE_PRINT in podcast_movies.py.
RUN python -c "from huggingface_hub import hf_hub_download as d; d('csukuangfj/sherpa-onnx-pyannote-segmentation-3-0', 'model.onnx'); d('csukuangfj/speaker-embedding-models', '3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx')"
COPY app.py job_progress.py podcast_import.py podcast_movies.py ./
COPY static ./static
EXPOSE 5000
# One worker: jobs live in memory and run one at a time. -t 0: long uploads are fine.
CMD gunicorn -w 1 --threads 8 -t 0 -b 0.0.0.0:${PORT} app:app

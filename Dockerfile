FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd -m -u 1000 studio
COPY --chown=studio:studio . .
USER studio
EXPOSE 7860
CMD ["python", "-m", "app.web", "--host", "0.0.0.0", "--port", "7860"]

# Imagem única: API + página + artefatos aprovados (Hugging Face Spaces ou Render)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860

# Hugging Face Spaces roda o contêiner com o usuário 1000
RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app trajetoseguro ./trajetoseguro
COPY --chown=app artefatos ./artefatos

USER app
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/saude', timeout=4)"

CMD ["sh", "-c", "uvicorn trajetoseguro.interface.app:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers"]

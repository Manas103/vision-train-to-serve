# The inference service: FastAPI + ONNX Runtime on CPU, non-root.
#   docker build -t vision-train-to-serve .                      (expects artifacts/model.onnx)
#   docker build --target lambda -t vision-train-to-serve:lambda .   (AWS Lambda: model from S3)
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080
RUN useradd --system --uid 10001 app
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY vtts/__init__.py vtts/data.py vtts/export.py vtts/
COPY serve/ serve/
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=2)"
CMD ["sh", "-c", "exec uvicorn serve.app:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS:-1}"]

# AWS Lambda: the same app behind the AWS Lambda Web Adapter; the model comes from S3
# (MODEL_S3_URI) at cold start, so the image carries no weights
FROM public.ecr.aws/awsguru/aws-lambda-adapter:0.8.4 AS adapter
FROM runtime AS lambda
COPY --from=adapter /lambda-adapter /opt/extensions/lambda-adapter
RUN pip install --no-cache-dir boto3==1.35.99
ENV AWS_LWA_READINESS_CHECK_PATH=/health AWS_LWA_PORT=8080
USER 10001

# default target: the service with the model baked in
FROM runtime AS service
ARG MODEL=artifacts/model.onnx
COPY ${MODEL} /models/model.onnx
ENV MODEL_PATH=/models/model.onnx
USER 10001

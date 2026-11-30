# 백엔드(FastAPI) 이미지. 저장소 루트에서 빌드한다:  docker build -t fault-ratio .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INTERNAL_API_ENABLED=false

WORKDIR /app

# 의존성을 먼저 설치해, 코드만 바뀌면 이 층은 캐시를 다시 쓴다
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 실행에 필요한 코드와 기준표 데이터만 복사한다 (.env, 테스트, 평가 결과는 이미지에 넣지 않는다)
COPY backend/app ./app

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# --host 0.0.0.0 이어야 컨테이너 밖에서 접속된다. 세션이 서버 메모리라 워커는 1개로 둔다
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir "openenv==0.14.0" "fastmcp>=3.4,<4" "pandas>=2.2" "uvicorn>=0.30"
COPY carbenv carbenv
COPY data data
ENV PORT=8000
EXPOSE 8000
CMD ["python", "-m", "carbenv.server.app"]

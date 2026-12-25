FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY . .
ENV HF_HUB_OFFLINE=1
EXPOSE 8767
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8767"]

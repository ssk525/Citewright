FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# The CPU build of PyTorch is far smaller than the default one.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir .
COPY data/papers.csv ./data/papers.csv
EXPOSE 8000
CMD ["uvicorn", "citewright.api:app", "--host", "0.0.0.0", "--port", "8000"]

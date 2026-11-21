# Model server or gateway image. Build: docker build -f deploy/Dockerfile -t nanoserve .
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
WORKDIR /app
COPY pyproject.toml README.md ./
COPY nanoserve ./nanoserve
RUN pip install --no-cache-dir .
EXPOSE 8000
ENTRYPOINT ["python", "-m"]
CMD ["nanoserve.gateway", "--help"]

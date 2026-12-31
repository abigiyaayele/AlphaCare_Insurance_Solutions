FROM python:3.12-slim

# LightGBM needs the OpenMP runtime, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml requirements.lock README.md ./
COPY src ./src
RUN pip install --no-cache-dir -c requirements.lock -e ".[dashboard]"
COPY configs ./configs
COPY examples ./examples
COPY dashboard.py ./

RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8501
# Build the results on first start, then serve them.
CMD ["sh", "-c", "[ -f models/price.joblib ] || alphacare run; exec streamlit run dashboard.py --server.address=0.0.0.0 --server.headless=true"]

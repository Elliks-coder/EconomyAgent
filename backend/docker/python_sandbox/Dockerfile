FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-dejavu-core \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    matplotlib \
    numpy \
    openpyxl \
    pandas \
    plotly \
    scipy \
    seaborn \
    statsmodels \
    yfinance

WORKDIR /workspace

CMD ["python", "--version"]

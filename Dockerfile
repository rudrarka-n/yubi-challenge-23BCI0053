# Reproducible container: base image pinned by digest, uv pinned, dependencies from uv.lock (--frozen).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1

RUN pip install --no-cache-dir uv==0.11.32

WORKDIR /app
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-install-project
COPY src ./src
COPY tests ./tests
RUN uv sync --frozen

# `docker run callguard` runs the full demo; `docker run callguard test` runs the test suite.
COPY docker-entrypoint.sh /usr/local/bin/entry
RUN chmod +x /usr/local/bin/entry
ENTRYPOINT ["entry"]
CMD ["run"]

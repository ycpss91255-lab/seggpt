FROM seggpt-i44-rust:local
RUN apt-get update && apt-get install -y --no-install-recommends strace && \
    rm -rf /var/lib/apt/lists/*

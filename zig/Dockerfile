# Upstream TensorFold (https://github.com/ashhart/TensorFold) native Zig CUDA engine for
# Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 on NVIDIA DGX Spark (sm_121):
#   - tensorfold-native (HTTP OpenAI & Anthropic-compatible server with native muse_glimmer CUDA + DFlash-2)
#   - libtfgrammar.so   (xgrammar v0.2.8 for structured output & required tool calls)
# Built on NVIDIA's PyTorch container, which ships CUDA 13, nvcc, and cuBLAS.
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake make curl xz-utils git \
    && rm -rf /var/lib/apt/lists/*

ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG ZIG_MIRRORS="https://zig.linus.dev/zig"
RUN ok=0; \
    for base in ${ZIG_MIRRORS} "https://ziglang.org/download/${ZIG_VERSION}"; do \
      url="${base%/}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"; echo "zig: trying ${url}"; \
      if curl --connect-timeout 20 --max-time 300 --retry 3 --retry-delay 5 --retry-max-time 600 -fsSL -o /tmp/zig.tar.xz "${url}" && \
         echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; then ok=1; break; fi; \
      rm -f /tmp/zig.tar.xz; \
    done; \
    [ "$ok" = 1 ] || { echo "zig ${ZIG_VERSION}: no source served the pinned sha256" >&2; exit 1; }; \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version

ARG SM=121
ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF=7436b454110b83aca95f830a3383b5ad81c149c8
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa

# Fetch upstream TensorFold at the pinned commit and apply the Muse-Glimmer-1.5 GB10 patch series
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"
COPY patches-upstream /opt/tf-patches-upstream
RUN cd /tensorfold && \
    for p in /opt/tf-patches-upstream/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; done

# Build tensorfold-native for sm_121 (includes native muse_glimmer CUDA kernels + W4A16_NVFP4 DFlash-2)
RUN cd /tensorfold && \
    mkdir -p /opt/tensorfold/bin /opt/tensorfold/lib /opt/tensorfold/share/doc/tensorfold && \
    /opt/zig/zig build native \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=${SM} -Doptimize=fast -j4 && \
    cp zig-out/native/bin/tensorfold-native /opt/tensorfold/bin/ && \
    test -x /opt/tensorfold/bin/tensorfold-native

# Build libtfgrammar.so (xgrammar v0.2.8) for structured output & required tool calls
RUN git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules \
      https://github.com/mlc-ai/xgrammar /deps/xgrammar && \
    test "$(git -C /deps/xgrammar rev-parse HEAD)" = "${XGRAMMAR_COMMIT}" && \
    cd /tensorfold && \
    /opt/zig/zig build grammar -Dxgrammar=/deps/xgrammar -Doptimize=ReleaseFast --prefix /grammar -j4 && \
    cp /grammar/native/lib/libtfgrammar.so /opt/tensorfold/lib/ && \
    for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES; do \
      if [ -e "/tensorfold/$f" ]; then cp -a "/tensorfold/$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done && \
    rm -rf /tensorfold /deps /grammar /root/.cache/zig

# Build TurboJPEG 3.1.4.1 and libwebp 1.6.0 for native JPEG/WebP vision inputs
ARG JPEG_TURBO_VERSION=3.1.4.1
ARG JPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG WEBP_VERSION=1.6.0
ARG WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
RUN mkdir -p /codecs && cd /codecs && \
    curl -fsSL -o jpeg.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${JPEG_TURBO_VERSION}/libjpeg-turbo-${JPEG_TURBO_VERSION}.tar.gz" && \
    echo "${JPEG_TURBO_SHA256}  jpeg.tar.gz" | sha256sum -c - && tar -xzf jpeg.tar.gz && \
    cmake -S "libjpeg-turbo-${JPEG_TURBO_VERSION}" -B jpeg-build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/codecs/jpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF && \
    cmake --build jpeg-build -j4 --target install && \
    curl -fsSL -o webp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${WEBP_VERSION}.tar.gz" && \
    echo "${WEBP_SHA256}  webp.tar.gz" | sha256sum -c - && tar -xzf webp.tar.gz && \
    cmake -S "libwebp-${WEBP_VERSION}" -B webp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_INSTALL_PREFIX=/codecs/webp -DCMAKE_INSTALL_LIBDIR=lib -DWEBP_BUILD_ANIM_UTILS=OFF \
      -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
      -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF && \
    cmake --build webp-build -j4 --target install && \
    cp -P /codecs/jpeg-turbo/lib/libturbojpeg.so.0* /codecs/webp/lib/libwebpdecoder.so.3* /opt/tensorfold/lib/ && \
    rm -rf /codecs

ARG IMAGE_HASH
LABEL tf.hash=${IMAGE_HASH} tf.engine=zig-muse-glimmer tf.repo=${TF_REPO} tf.ref=${TF_REF}
ENV PATH=/opt/tensorfold/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/tensorfold/lib:${LD_LIBRARY_PATH} \
    TENSORFOLD_LIBTURBOJPEG=/opt/tensorfold/lib/libturbojpeg.so.0 \
    TENSORFOLD_LIBWEBP=/opt/tensorfold/lib/libwebpdecoder.so.3
WORKDIR /workspace

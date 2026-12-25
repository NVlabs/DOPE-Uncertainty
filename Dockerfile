# DOPE-Uncertainty (ICRA 2021): the authors' run.py and run_realworld.py on the
# 21 bundled demo images with the released Corn networks, headless, compared
# with the authors' tracked result files.
#
#   bash docker/fetch_weights.sh <weights>        # 4 files, about 1.2 GB
#   docker build -t dope-uncertainty:demo .
#   docker run --rm --init --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
#       -v /usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro \
#       --network none -v <weights>:/weights:ro dope-uncertainty:demo
#
# visii initialises the OptiX denoiser and hangs without the driver file nvoptix.bin,
# which the NVIDIA container toolkit does not always mount.
# To keep the results add: -e OUT=/out -v <writable dir>:/out
# Without a GPU: -e CPU=1 (visii replaced by docker/cpu/visii.py, .cuda() ignored).
# The tracked files are never changed: the demo works on a temporary copy.
FROM python:3.8-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb xauth libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        libvulkan1 libglu1-mesa libgomp1 libegl1 libx11-6 \
        libxrandr2 libxinerama1 libxcursor1 libxi6 \
    && rm -rf /var/lib/apt/lists/*

# visii 0.1.0a6 is the last release with visii.cleanup(), which the code calls
RUN pip install --no-cache-dir numpy==1.23.5 scipy==1.5.4 scikit-learn==0.24.2 \
        matplotlib==3.3.4 opencv-python==4.5.1.48 pyrr==0.10.3 pyquaternion==0.9.9 \
        simplejson==3.17.2 PyYAML==5.4.1 Pillow==8.4.0 visii==0.1.0a6

RUN pip install --no-cache-dir torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cu118

COPY README.md /opt/dope/
COPY config /opt/dope/config
COPY content /opt/dope/content
COPY src /opt/dope/src
COPY uncertainty_quantification /opt/dope/uncertainty_quantification
COPY docker /opt/dope/docker

ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1 MPLCONFIGDIR=/home/demo/.mpl
RUN useradd -m -u 1000 demo
USER demo
WORKDIR /opt/dope
CMD ["bash", "docker/run_demo.sh"]

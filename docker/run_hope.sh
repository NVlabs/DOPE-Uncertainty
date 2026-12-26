#!/usr/bin/env bash
# Extra: the three released Corn networks on the real HOPE-Image validation
# images (https://github.com/swtyree/hope-dataset, hope_image_valid.zip, 50 MB,
# unpacked and mounted at /hope), with the authors' inference and analysis code.
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
weights="${WEIGHTS:-/weights}"
# CPU=1: no GPU and no visii (see docker/cpu)
if [ "${CPU:-0}" = 1 ]; then export PYTHONPATH="$src/docker/cpu"; fi
out="${OUT:-$(mktemp -d)}"
work="$(mktemp -d)"
cp -r "$src/." "$work/"
# torchvision looks for VGG19 here before downloading it
export TORCH_HOME="$work/torch"
mkdir -p "$TORCH_HOME/hub/checkpoints"
ln -s "$weights/vgg19-dcbb9e9d.pth" "$TORCH_HOME/hub/checkpoints/"
cp "$weights/Corn.pth" "$work/content/dope_network/Corn.pth"
cp "$weights/Corn_full.pth" "$work/content/dope_network_full/Corn_full.pth"
cp "$weights/Corn_visii.pth" "$work/content/dope_network_visii/Corn_visii.pth"
cd "$work/uncertainty_quantification"
python "$src/docker/prepare_hope.py" "${HOPE:-/hope}" "$work/hope_in"
# The "full" network needs image sides divisible by 32. The upstream config holds
# the values for 1920x1080 images as comments: 8 rows of padding, height 544.
sed -e 's/^downscale_height: 400 .*/downscale_height: 544/' \
    -e 's/^padding_added_height: 0 .*/padding_added_height: 8/' \
    ../config/config_pose_webcam_visii.yaml > "$work/hope.yaml"
models=(Corn Corn_full Corn_visii)
timeout 3000 xvfb-run -a python inference.py --model "${models[@]}" --object Corn \
  --data "$work/hope_in" --outf "$out/hope" --suffix '*.png' --transform_hope --ensemble \
  --config "$work/hope.yaml" >"$out/hope.log" 2>&1 || { tail -30 "$out/hope.log"; exit 1; }
timeout 900 python post_inference.py --model "${models[@]}" --object Corn \
  --raw_data "$out/hope/raw_data.json" --resultf "$out/hope" >>"$out/hope.log" 2>&1 || { tail -30 "$out/hope.log"; exit 1; }
cat "$out/hope/correlation_summary.json"
python "$src/docker/analyse_hope.py" "$out/hope/raw_data.json" \
  "$src/content/models/grocery/Corn/google_16k/textured_simple.obj"

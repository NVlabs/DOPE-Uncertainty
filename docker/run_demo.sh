#!/usr/bin/env bash
# Run the authors' two example scripts, unchanged, on a copy of the repository.
# Exit code 0: the working parts are fine. STRICT=1: 0 only if the preset criterion is met.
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
# Remove the authors' results from the copy, so nothing old can be compared.
rm -rf "$work"/uncertainty_quantification/output/test_result*
cd "$work/uncertainty_quantification"
for s in run run_realworld; do
  echo "[demo] $s.py"
  # inference.py opens a cv2 window, so it needs a (virtual) display
  timeout 3600 xvfb-run -a python "$s.py" >"$out/$s.log" 2>&1 || { tail -30 "$out/$s.log"; exit 1; }
  # run.py ignores the exit code of its steps, so look at what they wrote
  [ -s "output/test_result${s#run}/raw_data.json" ] || { tail -30 "$out/$s.log"; exit 1; }
done
if [ "${THREE:-1}" = 1 ]; then
  echo "[demo] three networks (same commands as run.py, plus Corn_visii)"
  timeout 3600 xvfb-run -a python inference.py --model Corn Corn_full Corn_visii --object Corn \
    --data output/test --outf output/test_result_three --suffix '*.png' --transform_visii \
    --config ../config/config_pose_webcam_visii.yaml --ensemble >"$out/three.log" 2>&1 || tail -30 "$out/three.log"
  timeout 3600 python post_inference.py --model Corn Corn_full Corn_visii --object Corn \
    --raw_data output/test_result_three/raw_data.json \
    --resultf output/test_result_three >>"$out/three.log" 2>&1 || tail -30 "$out/three.log"
fi
cp -r output/test_result* "$out/"
python "$src/docker/check.py" --ours "$out" --authors "$src/uncertainty_quantification/output" \
  --mesh "$src/content/models/grocery/Corn/google_16k/textured_simple.obj"

#!/usr/bin/env bash
# Download the authors' three released Corn networks (about 600 MB) from the
# public Google Drive folder linked in the README, and torchvision's VGG19
# (575 MB), and check their hashes. detector.py:274 asks torchvision for VGG19
# only to build the "full" network; the authors' weights then replace it.
# Usage: bash docker/fetch_weights.sh <output dir>
set -euo pipefail
out="${1:?usage: fetch_weights.sh <output dir>}"
mkdir -p "$out"
fetch() {
  local name="$1" url="$2" sha="$3"
  if ! echo "$sha  $out/$name" | sha256sum -c --status 2>/dev/null; then
    # An interrupted download continues from its .part file
    curl -fL --retry 5 -C - -o "$out/$name.part" "$url"
    mv "$out/$name.part" "$out/$name"
  fi
  echo "$sha  $out/$name" | sha256sum -c
}
drive() { echo "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"; }
fetch Corn.pth       "$(drive 1DY2FhjRKLGDM_8baMRKbHqSB4jd_h_Vo)" 651c0071be97256b91a643dbcef52d042d5fbf8eef129ca73e008c55937a582e
fetch Corn_full.pth  "$(drive 1JwCAD_Ptq6O8t30ooLeAGKkl6psZE0sK)" b15c76c1aaa16984a095b0785d4ed90f8104b070345c36e98090973b62eaeb69
fetch Corn_visii.pth "$(drive 1Y6CBPqvR58MeOrW5QUrSnJmuZ62njeYT)" 16b7bfd78f8c843d10e052e0d5875b67587a1e0e8cb094d15f5f338a3e316375
fetch vgg19-dcbb9e9d.pth https://download.pytorch.org/models/vgg19-dcbb9e9d.pth dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44

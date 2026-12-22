#!/usr/bin/env bash
# results/figures/*.pdf -> the images of the README, in assets/readme. Needs pdftoppm and ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p assets/readme
image() { pdftoppm -r 220 -png -singlefile "results/figures/Fig$1.pdf" "assets/readme/$2"; }
image 1 protocol; image 2 runs; image 3 tap; image 4 who_gains; image 5 examples
# Figure 1 without its panel (b), which the moving image shows
ffmpeg -y -loglevel error -i assets/readme/protocol.png -vf "crop=iw:ih*0.497:0:0,drawbox=0:0:44:36:white:fill" assets/readme/p.png
mv assets/readme/p.png assets/readme/protocol.png

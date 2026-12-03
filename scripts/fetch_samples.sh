#!/usr/bin/env bash
# Download the demo clips from Pexels (free licence: https://www.pexels.com/license/).
# The clips are not stored in git; this script fetches them on demand.
set -euo pipefail

cd "$(dirname "$0")/../samples"

fetch() {
  local name="$1" url="$2"
  if [[ -s "$name" ]]; then
    echo "  have $name"
  else
    echo "  get  $name"
    curl -fsSL --retry 3 -o "$name.part" "$url" && mv "$name.part" "$name"
  fi
}

echo "Fetching demo clips into samples/ ..."
fetch kitchen_chefs_wide.mp4  https://videos.pexels.com/video-files/3768941/3768941-hd_1280_720_25fps.mp4
fetch kitchen_cafe_wide.mp4   https://videos.pexels.com/video-files/37804847/16035783_1280_720_60fps.mp4
fetch kitchen_team_prep.mp4   https://videos.pexels.com/video-files/4123258/4123258-hd_1280_720_30fps.mp4
fetch sink_handwash.mp4       https://videos.pexels.com/video-files/5593487/5593487-hd_1280_720_60fps.mp4

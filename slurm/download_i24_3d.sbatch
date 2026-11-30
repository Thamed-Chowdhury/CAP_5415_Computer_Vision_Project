#!/bin/bash
#SBATCH --job-name=i24-3d-dl
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=logs/download_i24_3d-%j.log
# Downloads I24-3D (BMVC 2023) from the official Vanderbilt Box share, resuming on failure.
set -uo pipefail
DEST=${SLURM_SUBMIT_DIR:-$PWD}/data/i24_3d   # submit from the repository root
mkdir -p "$DEST"
URL="https://vanderbilt.app.box.com/index.php?rm=box_download_shared_file&shared_name=ncvi9ilxi98rvf240x9lc5zxu2ysmmtr&file_id=f_1300139559658"
EXPECTED=53525937000   # approx (Box listing: 53525.9 MB); exact check below via zip integrity
cd "$DEST"; hostname; date
for i in $(seq 1 20); do
  curl -sSL -A "Mozilla/5.0" -C - --retry 3 -o I24-3D.zip "$URL" && break
  echo "attempt $i failed, resuming in 30 s"; sleep 30
done
date; ls -l I24-3D.zip
unzip -l I24-3D.zip > I24-3D_ziplist.txt && tail -3 I24-3D_ziplist.txt

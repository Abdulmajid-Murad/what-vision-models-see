#!/bin/bash
# Download and unpack the public datasets of the layer-wise probes (second post) into $VFM_LAB/datasets.
# All are for research use; read each dataset's terms before using it. About 6 GB in all.
#
#   bash scripts/fetch_datasets.sh            # ADE20K, NYU Depth v2, SPair-71k and COCO val2017 panoptic
#   bash scripts/fetch_datasets.sh ade nyu    # some of them
set -euo pipefail
D="${VFM_LAB:-$(dirname "$0")/../lab}/datasets"
get() { mkdir -p "$(dirname "$1")"; curl -L --fail --retry 20 --retry-delay 10 --retry-all-errors -C - -sS -o "$1" "$2"; echo "ok $1"; }
want="${*:-ade nyu spair coco}"
for name in $want; do
  case $name in
    ade)
      get "$D/ade20k/ADEChallengeData2016.zip" http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
      unzip -q -n "$D/ade20k/ADEChallengeData2016.zip" -d "$D/ade20k" ;;
    nyu)
      get "$D/nyuv2/splits.mat" http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
      get "$D/nyuv2/nyu_depth_v2_labeled.mat" http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat ;;
    spair)
      get "$D/spair/SPair-71k.tar.gz" http://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz
      tar -xzf "$D/spair/SPair-71k.tar.gz" -C "$D/spair" ;;
    coco)
      get "$D/coco/panoptic_annotations_trainval2017.zip" http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip
      get "$D/coco/val2017.zip" http://images.cocodataset.org/zips/val2017.zip
      unzip -q -n "$D/coco/val2017.zip" -d "$D/coco"
      unzip -q -n -j "$D/coco/panoptic_annotations_trainval2017.zip" annotations/panoptic_val2017.json annotations/panoptic_val2017.zip -d "$D/coco/annotations"
      unzip -q -n "$D/coco/annotations/panoptic_val2017.zip" -d "$D/coco/annotations" ;;
    *) echo "unknown dataset: $name (ade, nyu, spair, coco)" >&2; exit 1 ;;
  esac
done

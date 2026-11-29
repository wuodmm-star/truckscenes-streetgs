#!/bin/bash
# Apply the density-control patches (addon/patches/*.patch) to a drivestudio checkout (github ziyc/drivestudio, e59bda4).
# Every change is gated by a config flag that defaults to OFF, so an unpatched run and a patched run with no flags
# set behave identically. usage: bash tools/apply_patches.sh /path/to/drivestudio
DS=${1:?usage: apply_patches.sh /path/to/drivestudio}
for p in "$(dirname "$0")"/../addon/patches/*.patch; do patch -p1 -N -d "$DS" < "$p" || exit 1; done

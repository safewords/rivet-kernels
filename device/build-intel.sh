#!/usr/bin/env bash
# Compiles the kernels to SPIR-V, for OpenCL and for Vulkan to load:
#   build-intel.sh [h264|hevc|av1][_enc]...   (all six by default)
#
# There are three forms of it. src/spirv is for Intel's drivers. src/mesa is for
# Mesa's (rusticl), which an AMD card has without ROCm: that one knows neither
# generic pointers nor tables in global memory, so definite.py gives every
# pointer its own kind of memory first. src/vulkan is shaders, for any card's
# Vulkan: vulkan.py makes them, of what definite.py has made.
#
# rustc has no such target. Its IR for NVIDIA is retargeted as text
# (retarget.py, which stops at what it does not know), LLVM's SPIR-V back end
# compiles that, and check_spv.py reads the result back on its own terms.
#
# Needs a rustup toolchain (RIVET_SPV_TOOLCHAIN, default 1.101.0) with
#   rustup target add nvptx64-nvidia-cuda
# an LLVM 22 with the SPIR-V target (LLVM_BIN; the toolchain's own llc has
# none), and python3.
set -euo pipefail
cd "$(dirname "$0")"
tc=${RIVET_SPV_TOOLCHAIN:-1.101.0}
llvm=${LLVM_BIN:-/opt/homebrew/opt/llvm@22/bin}
out=${SPV_OUT:-../src}
target=${CARGO_TARGET_DIR:-target}
bin=$(dirname "$(rustup which --toolchain "$tc" cargo)")
unset CARGO_PROFILE_RELEASE_LTO CARGO_PROFILE_RELEASE_CODEGEN_UNITS RUSTFLAGS
mkdir -p "$out/spirv" "$out/mesa" "$out/vulkan"
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
# -disable-lsr: llc's loop strength reduction makes integers of odd widths (i31),
# which its SPIR-V back end then widens WITHOUT a mask. The check below is of the
# machine IR just before it does, so one from anywhere else stops the build too.
# -disable-cgp: CodeGenPrepare has nothing to offer here, and makes OpIAddCarry.
llc() { "$llvm/llc" -mtriple=spirv64v1.2-unknown-unknown -O2 -disable-lsr -disable-cgp -verify-machineinstrs "$@"; }
[ $# -gt 0 ] || set -- h264 hevc av1 h264_enc hevc_enc av1_enc
for c in "$@"; do
  touch src/lib.rs
  PATH="$bin:$PATH" RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR="$target" cargo rustc -q --release \
    --target nvptx64-nvidia-cuda --features "$c,spirv" -- \
    -A warnings --emit=llvm-ir="$tmp/$c.nv.ll" -C lto=off -C linker=true
  python3 retarget.py "$tmp/$c.nv.ll" "$tmp/$c.ll"
  # No switches: SPIR-V names a block that several cases go to once in a phi,
  # LLVM wants it once per case, and Intel's translator between the two does not
  # make up for it: its compiler then crashes. check_spv.py refuses them.
  "$llvm/opt" -S -passes=lower-switch,verify "$tmp/$c.ll" -o "$tmp/$c.low.ll"
  llc -print-before=spirv-prelegalizer -filetype=obj "$tmp/$c.low.ll" -o "$tmp/$c.spv" 2> "$tmp/$c.mir" \
    || { grep -m5 -E 'ERROR|^\*\*\*' "$tmp/$c.mir" >&2; exit 1; }
  if sed -E 's/"[^"]*"//g; s/[%@][-a-zA-Z$._0-9]+//g' "$tmp/$c.mir" \
    | grep -wE -m3 's(2|3|4|5|6|7|9|1[0-57-9]|2[0-9]|3[013-9]|[45][0-9]|6[0-35-9]|[7-9][0-9]|[1-9][0-9]{2,})' >&2; then
    echo "$c: llc made an integer of an odd width" >&2; exit 1
  fi
  python3 check_spv.py "$tmp/$c.spv"
  python3 -c 'import sys, zlib; open(sys.argv[2], "wb").write(zlib.compress(open(sys.argv[1], "rb").read(), 9))' \
    "$tmp/$c.spv" "$out/spirv/$c.spv.z"
  ./sources.sh "$c" > "$out/spirv/$c.sources"
  echo "$out/spirv/$c.spv.z: $(wc -c < "$tmp/$c.spv") bytes, $(wc -c < "$out/spirv/$c.spv.z") compressed"

  # For Mesa. llc's own check of its machine code is off: it takes a constant that
  # several blocks share for one that does not reach them, and constants go to the
  # head of the module in the end. check_spv.py looks at the result either way.
  python3 definite.py "$llvm/opt" "$tmp/$c.ll" "$tmp/$c.mesa.ll"
  llc -verify-machineinstrs=0 -filetype=obj "$tmp/$c.mesa.ll" -o "$tmp/$c.mesa.spv"
  python3 check_spv.py "$tmp/$c.mesa.spv" --mesa yes
  python3 -c 'import sys, zlib; open(sys.argv[2], "wb").write(zlib.compress(open(sys.argv[1], "rb").read(), 9))' \
    "$tmp/$c.mesa.spv" "$out/mesa/$c.spv.z"
  cp "$out/spirv/$c.sources" "$out/mesa/$c.sources"
  echo "$out/mesa/$c.spv.z: $(wc -c < "$tmp/$c.mesa.spv") bytes, $(wc -c < "$out/mesa/$c.spv.z") compressed"

  # For Vulkan. With a directory in SPIRV_VAL_OUT the shaders are also put there
  # one by one, for `spirv-val --target-env vulkan1.2`.
  [ -z "${SPIRV_VAL_OUT:-}" ] || mkdir -p "$SPIRV_VAL_OUT/$c"
  python3 vulkan.py "$llvm/opt" "$tmp/$c.mesa.ll" "$tmp/$c.vk" ${SPIRV_VAL_OUT:+"$SPIRV_VAL_OUT/$c"}
  python3 -c 'import sys, zlib; open(sys.argv[2], "wb").write(zlib.compress(open(sys.argv[1], "rb").read(), 9))' \
    "$tmp/$c.vk" "$out/vulkan/$c.vk.z"
  cp "$out/spirv/$c.sources" "$out/vulkan/$c.sources"
  echo "$out/vulkan/$c.vk.z: $(wc -c < "$tmp/$c.vk") bytes, $(wc -c < "$out/vulkan/$c.vk.z") compressed"
done

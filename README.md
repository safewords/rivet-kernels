# rivet-kernels

rivet's GPU kernels for H.264, HEVC and AV1, compiled for the cards that run
them. Imported as `kernels`.

| Folder | Form | For | Loaded by | Made by |
|---|---|---|---|---|
| `src/ptx` | PTX, which the driver compiles | NVIDIA | [rivet-cuda](https://github.com/safewords/rivet-cuda) | `device/build.sh` |
| `src/amd` | machine code, one object for each family of chips | AMD | [rivet-hip](https://github.com/safewords/rivet-hip), [rivet-opencl](https://github.com/safewords/rivet-opencl) | `device/build-amd.sh` |
| `src/spirv` | SPIR-V, which the driver compiles | Intel | [rivet-opencl](https://github.com/safewords/rivet-opencl) | `device/build-intel.sh` |
| `src/mesa` | SPIR-V as Mesa can take it, which the driver compiles | AMD through Mesa | [rivet-opencl](https://github.com/safewords/rivet-opencl) | `device/build-intel.sh` |
| `src/vulkan` | shaders, one for each kernel, which the driver compiles | any card | [rivet-vulkan](https://github.com/safewords/rivet-vulkan) | `device/build-intel.sh` |

The drivers call this crate; it calls none of them, and no codec.

## Where the source is

The kernels are plain Rust in the codecs that use them, `src/gpu` of
[rivet-h26x](https://github.com/safewords/rivet-h26x-codecs) and of
[rivet-av1](https://github.com/safewords/rivet-av1), since a codec also runs
them on the CPU in its tests. `device/` is a crate for cards alone that takes
those files in by path and gives each kernel an entry point.

So only a rebuild needs the codecs. It looks for them beside this repository, as
they are in rivet-transcoder:

```text
crates/
  av1/       rivet-av1
  h26x/      rivet-h26x-codecs
  kernels/   this repository
```

## Rebuilding

After a kernel's source has changed, in `crates/kernels/device`:

```sh
./build.sh av1 av1_enc        # NVIDIA
./build-amd.sh av1 av1_enc    # AMD: about eight minutes for all six
./build-intel.sh av1 av1_enc  # Intel, AMD through Mesa, and Vulkan
```

Each script says at its top what it needs. Without names it builds all six. To
be quicker, run one name in each of several shells, each with its own
`CARGO_TARGET_DIR`.

Beside each result a `.sources` file has the checksums of what it was made from.
A test of rivet-codec's compares them with the codecs' source, so a kernel
cannot change without its builds. That test is not here because this repository
does not have the source.

## Why Mesa has a form of its own

An AMD card without ROCm gets its OpenCL from Mesa (rusticl), and the SPIR-V that
Intel's driver takes brings that one down: it knows no generic pointers, takes no
tables in global memory and reads no constant expressions. `device/definite.py`
gives each pointer the kind of memory it points to, and stops the build where
that cannot be proven. It also works out addresses as integers and finishes each
division itself, because Mesa loses pointers when it unrolls loops, and divides
inexactly. The kernels' source is the same, and so are their results.

What it makes can be checked without a card: Mesa's software device runs it
(`RUSTICL_ENABLE=llvmpipe` with `RIVET_OPENCL_ANY=1`), and Mesa built with
`-Dtools=drm-shim` compiles it for a named chip, `AMDGPU_GPU_ID=polaris12`.

## The shaders for Vulkan

Vulkan takes SPIR-V as well, but a shader's: pointers may not be worked out,
branches have to nest, and there are no arguments. LLVM's back end does not make
that of kernels, so `device/vulkan.py` does, from what `definite.py` has made for
Mesa. It lets LLVM nest the branches, turns every address into a number that
becomes a pointer for one read or write, and stops at an instruction it does not
know. With `SPIRV_VAL_OUT=<directory>` the build also leaves each shader there by
itself, for Khronos's `spirv-val --target-env vulkan1.2`, which passes all of them.

## Features

`ptx`, `amd`, `spirv`, `mesa` and `vulkan` choose what is compiled in; a program carries only the
forms its drivers load. `sources` adds the checksums, for the test.

## Committing

Formatting, clippy (with its pedantic lints) and the tests are checked before
a commit, so that what is pushed has passed them. Turn the hook on once in
each clone:

```sh
git config core.hooksPath .githooks
```

It runs the commands in [`.githooks/checks`](.githooks/checks) when a commit
stages something they could judge, and refuses the commit at the first that
fails.

## Licence

See [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE).

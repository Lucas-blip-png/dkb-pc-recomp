# Pack tools for `frame_gen_by = fsr4`

`runtime/vk_fsr4fi.c` makes the in-between frame with the passes of AMD's ML frame generation (Frame Generation
4.0.2). Nothing of AMD's is in this repository: the passes, their weights and their order come from a **pack** made on
your own machine from your own copy of AMD's library, and the pack stays under `build/`.

- `mkpack.py <recording> <pack folder> [--hudless <recording>]` makes the pack from a recording of the library at one
  output size. It refuses a recording that breaks what the runtime assumes (see its header).
- `fp8rewrite.py`, `i64tex_rewrite.py`, `halfimage_rewrite.py` change the three things in AMD's shaders that a driver
  may not take: 8-bit float matrices (kept as bytes, converted in software by `fp8soft.py`), a sampled image declared
  with a 64-bit integer type, and images declared with a 16-bit float type. `mkpack.py` runs them; each also runs on
  one file.

They need `spirv-as` and `spirv-dis` (SPIRV-Tools) on PATH.

## The recording

A recording is a folder with `trace.log` (the library's Vulkan calls: its images, buffers, pipelines and, per frame,
its clears, copies and dispatches with what each binds), the shaders it handed to the driver
(`pipe-NNN-<entry>.spv`) and the dumps of its constants, weights and 1x1 image (`buf-0.raw`, `buf-2.raw`,
`buf-4.raw`). The host that makes one is not part of this repository yet: it loads AMD's Windows library, so it runs
under Wine.

## Tests

`tests/fsr4fi_pack_test.py` and `tests/fsr4fi_rewrite_test.py` (`fsr4fi-pack`, `fsr4fi-rewrite` in
`tests/manifest.toml`) run on recordings and shaders they write themselves.

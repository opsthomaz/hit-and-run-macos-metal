# Metal renderer (`libs/pure3d/pddi/mtl/`, macOS only)

Third pddi beside GL and Vulkan; mirrors `pddi/vk` file by file (`vkX` -> `mtlX.mm/.hpp`, `pvk` -> `pmtl`, `g_pvk` ->
`g_pmtl`). Goal: the Vulkan renderer's picture (through MoltenVK) on Metal directly. Vulkan stays the default.
`SHAR_RENDERER=metal` or ini `renderer=metal`, or Options > Graphics > Renderer (macOS builds; next start).

## Where it stands (integrated: draws the game, sun Low and High)
- Everything is real, the sun too (section "Sun" below). The four groups' code (tex, pipeline, con/mat/dev, post) built together unchanged;
  the one fix was the core's `EndRendering` (below). On an M4 next to Vulkan (`SHAR_SUN=0`), by screenshot: legal
  screen, boot movies, main menu (`skipmovie`), `skipfe demo l1` (default: 4x, soft-pack: SSAO + bloom, softlit
  characters), `skipfe l1` tutorial popup and pause menu (screen capture), `demo l4` 2x `SHAR_POST=0`, `demo l7`
  no MSAA + toon-pack (depth outlines) + two `SHAR_RESIZE_SCRIPT` resizes. No difference found beyond run-to-run ones.
- `MTL_DEBUG_LAYER=1` silent in all of those; `MTL_SHADER_VALIDATION=1` too on the menu and `demo l1`. Exit 0 always.
- Speed, `demo l1` 800x600 4x soft-pack: 60 fps capped with every frame in 9-20 ms; uncapped ~680 fps against
  Vulkan's ~580 (round 2 below).
- Sun: Low as Vulkan's (the default on both: compare like with like, or `SHAR_SUN=0` on both), High ray traced
  (single-sampled, ~57 fps at 800x600 on the M4: see "Sun").
- Not run: Metal failing -> Vulkan fallback, mods, the mod-only refraction shader (`CaptureScreen` is exercised by
  the pause menu only), anisotropy/mipmap setting changes mid-run, Linux build.
- Reviewed against `pddi/vk` file by file and the whole matrix run again at the end: "Final review" below.

## Final review (M4, macOS 27, 800x600 window, Metal next to Vulkan, by screenshot; one instance at a time)
- Read against `pddi/vk` file by file (the `vk` sources with `pvk` -> `pmtl` diffed against these): con, mat, dev,
  display and tex differ only where the API does; pipeline, post and core keep the same state handling, D3D8 blend
  table, clear rules, scissor clamp, retire-by-frame and 16-chunk ring. Nothing found that Vulkan does and Metal lacks
  beyond the list under "Open". No `TODO(metal)` left.
- Same picture as Vulkan, exit 0: legal screen, boot movies, main menu, Options > Graphics, `demo l1`-`l7` (both at
  the default Low shadows), `skipfe l1 m1 nofail` (loading screen, tutorial, objective HUD), Kwik-E-Mart interior, race
  briefing, `SHAR_MSAA=0`/`2`/4x, ini `shaders=no`, toon-pack, vanilla-pack + `antialiasing=0`, `SHAR_SUN=0`, two
  resizes then minimise and restore, quit in bootup, front end, loading, gameplay. Metal only: `SHAR_POST=0`;
  `shadows=high` on `demo l1`-`l7` (cars and characters cast); F9 low -> high -> off -> low -> high by its log lines.
- `MTL_DEBUG_LAYER=1` silent in every Metal run; `MTL_SHADER_VALIDATION=1` too on boot, menu, `demo l1`-`l7`,
  `SHAR_POST=0`, `shaders=no`, toon, vanilla, High `demo l1`, the `*.spv` pack.
- `*.spv` in the game, first time: a pack with `post/vulkan/test.spv` (scene), `post/vulkan/tonemap.spv` (final) and
  `*chars/* = materials/vulkan/softlit.spv` (vanilla-pack's examples) in `demo l1`: same picture as Vulkan, no message.
- Gamma: window captured after the gamma pass (test dylib), menu, mean colour Metal / Vulkan: 1.0 78.0 70.5 79.0 /
  77.7 70.2 79.1; 1.6 115.9 108.5 117.5 / 116.0 108.6 117.5.
- Frame times, `demo l1`, 4x, soft-pack, Low shadows (`SHAR_FRAME_LOG=1`, frames per 5 s): capped 60 with vsync on or
  `SHAR_VSYNC=0`: 299-300 of 300 in 9-20 ms on both. `SHAR_VSYNC=0 SHAR_FPS_CAP=1000`: Metal ~2850 (1-2 ms 2700, 3-8 ms
  110), Vulkan ~2400 (1-2 ms 2000, 3-8 ms 380). `SHAR_SUN=0`: Metal ~3400, Vulkan ~2950. High: Metal 280-370 with
  12-70 frames of 21-50 ms.
- Long session, Low: `skipfe incar autopass5 nofail l2 m7`, 28 minutes, 69 missions from L2 M7 through L3, L4, L5 and
  L6 into L7 (five level loads), exit 0. Footprint (`footprint <pid>` every 20 s): 441 MB once L2 is in, 449-490 MB
  after, no trend (461 at 3 min, 480 at 10, 481 at 19, 489 at 28). Vulkan over the first 8 minutes of the same kind of
  run (L1 M7 into L2): 610-635 MB; Metal there 448-481. The save prompt at the end of a level needs the cursor parked
  on YES: `SHAR_MOUSE_SCRIPT="400,354@8000,400,354@10500,..."` (every 2.5 s) and Enter every 4 s (`28@t-t+200`);
  the save goes to the run directory.
- Long session, High: `shadows=high`, `skipfe incar autopass5 nofail l3 m6`, 12.5 minutes, 30 missions through L4
  into L5 (two level loads), exit 0: 927 MB once L3 is in, 929-968 MB after (957 at 4 min, 964 at 8, 968 at 12).
  High holds about 480 MB more than Low (structures in 32 MB heaps, the geometry and map buffers): not looked into.
- GL and Vulkan `demo l1` draw as before; `nm -u build-macos/libpddigl.a`: no global new/delete.

## Stabilisation round 1 (M4, 800x600 window, Metal next to Vulkan with `SHAR_SUN=0` on both, by screenshot)
- Same picture, exit 0, `MTL_DEBUG_LAYER=1` silent in every Metal run: legal screen, boot movies, main menu, Options >
  Graphics (`skipmovie` + key script), `demo l1`-`l7`, `skipfe l1 m1 nofail` (loading screen, tutorial popup, objective
  HUD), race briefing (`skipfe tp11 race1`), Kwik-E-Mart interior (`skipfe l1 tp2`, `SHAR_TP_POS` at the door, action =
  mouse button: `SHAR_KEY_SCRIPT=1000@..`, not E), `SHAR_MSAA=0/2`/4x, `SHAR_POST=0`, `shaders=no`, soft/toon/vanilla
  packs, two resizes then minimise and restore, quit in bootup, front end, loading, gameplay and pause.
  `MTL_SHADER_VALIDATION=1` too: boot, menu, `demo l1` (soft), `l3` toon, `l7` vanilla no MSAA, `l5` 2x no post.
- Fixed: `SHAR_POST=0` still loaded and built the pack's passes from the second frame on (`CheckForChanges` went on
  with `s_state` -1); a full transient ring is now reported once.
- Frame times, `demo l1`, 4x, soft-pack (`SHAR_FRAME_LOG=1`, frames per 5 s): capped 60, vsync on or `SHAR_VSYNC=0`:
  ~299 of 300 in 9-20 ms on both. `SHAR_VSYNC=0 SHAR_FPS_CAP=1000`: Metal ~1620 frames (1-2 ms 400, 3-8 ms 1200),
  Vulkan ~2900 (1-2 ms 2480, 3-8 ms 410). Metal's command buffers take 2.5 ms on the GPU (`GPUEndTime -
  GPUStartTime`) whatever the MSAA or post setting, 1.1 ms when the frame is not presented (then ~750 fps): the cost
  is in presenting each frame, not in the drawing. Layer colour space and `maximumDrawableCount` 2 change nothing.
- Gamma: the screenshots are taken before the gamma pass (both renderers). Checked once with a temporary readback
  through the present pipeline: 1.6 brightens as expected. `gamma=1.6` in a three-line test ini never reached
  `SetGamma` (only the defaults' 1.0 did): not looked into, not the renderer's.
- Minimise has no script: test dylib (`DYLD_INSERT_LIBRARIES`, miniaturize/deminiaturize on the main queue) with the
  game started directly, since play.sh's bash drops DYLD variables. Frames go on at 60 while minimised, as Vulkan.
- Vulkan (not Metal): `SHAR_POST=0` crashes at start in `pvkPostRun` -> `LoadConfig` -> `vkCreateGraphicsPipelines`,
  same fall-through in vkpost.cpp `CheckForChanges`, there without `Setup`. On `main` too; left alone. Use
  `shaders=no` for a Vulkan reference without post.
- GL and Vulkan `demo l1` draw as before.

## Stabilisation round 2 (same set-up; test ini now `#System`, see below)
- Round 1's scratch `simpsons.ini` began with `[System]`: the section tag is `#System` (configstring.h), so that
  file was never read and round 1 ran on defaults (its `shaders=no`, `gamma=` and `resolution=` did nothing; that is
  also why no "PDDI: 4x anti-aliasing" line appeared). Redone here with a file that is read.
- Same picture as Vulkan, exit 0, `MTL_DEBUG_LAYER=1` silent: legal screen, boot movies, main menu, `demo l1`-`l7`,
  `skipfe l1 m1 nofail` (loading screen, letterboxed intro, tutorial popup, objective HUD), race briefing, Kwik-E-Mart
  interior, `SHAR_MSAA=0`/`2`, ini `antialiasing=2` + `mipmaps=no`, `SHAR_POST=0`, ini `shaders=no`, `toon-pack`,
  `vanilla-pack` + `antialiasing=0`, two resizes then minimise and restore, quit in bootup, front end, loading,
  gameplay. `MTL_SHADER_VALIDATION=1` too: boot, menu, `demo l1`-`l7`, `SHAR_POST=0`, `shaders=no`, toon, vanilla.
- Mid-run changes, same log lines and picture as Vulkan: M key (shaders off/on/off); Options > Graphics from the main
  menu by key script (anti-aliasing 4x -> 2x -> off -> 2x -> 4x, shaders soft -> toon -> vanilla -> off -> soft);
  hot reload in `demo l1` (a post pass edited, broken: "(failed)" and the pass left out, restored; `post.ini`
  rewritten; a material shader edited and restored).
- Gamma end to end: ini `gamma=1.6` reaches the present pass. Checked on the window itself (test dylib calling
  `CGWindowListCreateImage` on the game's own window: no screen-recording permission needed): menu at 1.0 and 1.6,
  the mean colour of the picture is the same on Metal and Vulkan to the byte in both.
- Fixed: the layer scaled the drawable up with the default linear filter (the window is in points, so 2x on a
  Retina screen): softer than Vulkan's on screen, and the reason for the uncapped frame rate gap (the main thread
  sat in `nextDrawable`). Now nearest, as MoltenVK sets it. `SHAR_SUN=0` left the stub's quality at Low (menu showed
  Shadows Low, Vulkan Off): now 0 as vksun.cpp.
- Frame times, `demo l1`, 4x, soft-pack (`SHAR_FRAME_LOG=1`, frames per 5 s): capped 60, vsync on or `SHAR_VSYNC=0`:
  ~299 of 300 in 9-20 ms on both. `SHAR_VSYNC=0 SHAR_FPS_CAP=1000`: Metal ~3400 frames (0 ms 130, 1-2 ms 3100, 3-8 ms
  160), Vulkan ~2900 (1-2 ms 2500, 3-8 ms 400). Before the filter fix Metal had ~1620.
- GL and Vulkan `demo l1` draw as before. `nm -u libpddigl.a`: no global new/delete.
- Test helpers (scratch): `SHAR_KEY_SCRIPT` for Options > Graphics from `skipmovie` with `SHAR_MOUSE_SCRIPT=5,5@8000`:
  Right x3 from 14 s, Enter, Up x6, Enter (21.5 s), then Down/Left/Right on the rows (Renderer, Anti-Aliasing,
  Shaders, Shadows, Wide HUD).

## Files and owners
| file | mirrors | state |
|---|---|---|
| `mtlcore.hpp/.mm` | vkcore (+ vkfuncs: none needed) | done; the contract, change only with every user in mind |
| `mtltex` | vktex | done |
| `mtlpipeline` | vkpipeline | done |
| `mtlcon`, `mtlmat`, `mtldev` | vkcon, vkmat, vkdev | done |
| `mtldisplay`, `mtlpost` | vkdisplay, vkpost | done (`Screenshot()` unimplemented as in Vulkan, never called) |
| `mtlsun` | vksun | done: Low and High |
Public parts of the headers are the contract; private members belong to the file's owner.

## Binding: Objective-C++ with ARC
- `.mm` sources, compiled as the rest (gnu++98, -fpermissive, the pddi heap's `pddi_new.h`). metal-cpp not used: it
  needs C++17 and the pddi classes are built as gnu++98.
- Structs and classes stay plain data (memset, copied) as the Vulkan ones. Metal objects in fields are
  `pmtl*Ref` (`__unsafe_unretained`; `void*` when a header is compiled as C++), owned by hand:
  `field = pmtlKeep([device newX...])`, later `pmtlCore::Retire` / `RetireObject` (GPU may still use it) or
  `pmtlDrop` (it cannot). ARC manages locals only. A new object assigned straight to a Ref is a build error
  (`-Werror=arc-unsafe-retained-assign`, the only warning on); a Ref local receiving one is the same mistake.
- Functions taking or returning Metal objects are declared under `#ifdef __OBJC__`; headers compile as C++ too.
- Autorelease: the core keeps one pool per frame, replaced in `Present`. Never call `Present`/`SwapBuffers` inside
  an `@autoreleasepool` block. Code outside the frame (init) uses its own block.
- No loader-thread Metal calls except `Retire*` (as Vulkan: resources are made on the render thread at first use).

## Shaders
- GLSL (glshaders.cpp, `#define PVK 1`) -> SPIR-V (`shar_glsl_compile` / `shar_spirv_compile`, unchanged) -> MSL
  (`shar_msl_compile`, SPIRV-Cross vendored in `port/third_party/spirv-cross`, tag vulkan-sdk-1.4.341.0, built into
  libshar_glslang on macOS only) -> `pmtlCore::NewFunction` (newLibraryWithSource; MSL 3.0, preserveInvariance,
  fast math as MoltenVK's default, `SHAR_MTL_FAST_MATH=0` for IEEE).
- Argument indices are the SPIR-V bindings (set ignored): uniform block / storage buffer / acceleration structure at
  binding N = buffer N (the programs' block: 0, `PMTL_BUFFER_BLOCK`), `sampler2D` at N = texture N + sampler N, push
  constants = buffer 14 (`PMTL_BUFFER_PUSH`), vertex attribute a = `attribute(a)` fed from buffer
  `PMTL_BUFFER_VERTEX + a` (16..19). A block used by both stages is bound to both.
- `shar_msl_options`: `invariantPosition` (game programs: on), `pointSize` (keep gl_PointSize: only for functions
  drawing points, hence `Program::vertexPoints`), `flipVertexY`, `mslVersion`. `shar_msl_shader` lists the
  function's used resources with their indices, `inputMask`, `rayQuery`.
- Ray queries: GL_EXT_ray_query -> `intersection_query` and `subgroupQuadSwap*` -> `spvQuadSwap` both convert and
  compile on the M4 (fragment and compute, tested outside the game). `pmtlCore::rayQuery` = supportsRaytracing +
  supportsRaytracingFromRender (true on M4: High shadows are possible here, unlike MoltenVK).
- User packs and mods: same sources as Vulkan. `*.spv` materials go through `FitSpirv` (kept), then MSL.
- `SHAR_MTL_DUMP=<existing folder>` writes every function's MSL; `SHAR_MTL_DEBUG=1` prints the source Metal
  rejects. No `metal` command-line compiler on this machine: errors only show at run time.

## Conventions against Vulkan (mtlcore.hpp has the same list)
- Clip z 0..1 as Vulkan; clip y up as GL. Vulkan's negative-height viewport = Metal's plain one: RenderState
  viewport/scissor (from the top) pass through. Vulkan's positive-height (flipped) draws: `flipVertexY`.
  Scissor must lie inside the target (Metal asserts): clamp.
- Framebuffer, texture and readback rows start at the top, as Vulkan: gl_FragCoord and UVs unchanged.
- Front face counter-clockwise as vkpipeline sets it (winding is judged on screen in both).
- Targets RGBA8Unorm + Depth32Float_Stencil8 (`PMTL_FORMAT_*`); textures BGRA8Unorm (0xAARRGGBB words) or BC1-3.
- Samples: 1/2/4 on Apple GPUs (8 asks clamp). Alpha-to-coverage in the pipeline state.
- No point fill (solid), strips always restart at 0xFFFF, no layouts/barriers, no descriptor sets.
- Depth/stencil tests are an MTLDepthStencilState (cache by key), not dynamic; stencil reference is dynamic.

## Core contract (`pmtlCore`, `g_pmtl`)
- Frame: `pmtlFrames` 2. `Cmd()` the frame's command buffer; `Encoder()` the core's render pass into `Target()`
  (begun on demand, load/store: contents kept); fetch it per draw. One encoder at a time: `EndRendering()` before a
  pass/blit/compute of your own on `Cmd()`.
- `EncoderGeneration()` changes with every new encoder and when the core drew with its own state (drawn clear):
  whoever caches encoder state (pipeline) re-sets everything then. `pmtlPipeline::Invalidate` for the rest.
- `Clear(...)`: the Vulkan renderer's vkCmdClearAttachments. Whole target with no pass open = the next pass's load
  action; else a drawn triangle (scissored).
- Uploads: `UploadBlit()` (blit encoder on a command buffer committed before the frame's) so they can be issued
  while the render pass is open; `UploadCmd()` for other encoders there (ends the blit; end yours).
- `Transient(size, align, &buffer, &offset)`: per-frame shared memory (uniforms: align `uniformAlignment`).
- `CreateBuffer` (shared = mapped, or private), `CreateImage` (private; `PMTL_USAGE_*`), `Retire`, `RetireObject`.
- MSAA: `msTarget` drawn until `ResolveTarget()` (colour averaged, depth/stencil sample 0, MS contents kept), then
  `scene`. Pipeline states are made for `ActiveSamples()`. `MultisampledDepth()` is sampleable (`DepthSamples()`).
- `Present`: gamma pass into the drawable (sRGB colour space, `SHAR_VSYNC=0` = displaySync off), readback for
  `SHAR_SHOT_EVERY`, commit; none while hidden/minimised. Layer follows `SDL_Metal_GetDrawableSize`. Layer filters
  nearest (the drawable is in points: the window server doubles it on Retina; linear is softer and slow).
- Draw seam (con <-> pipeline): `pipeline->Prepare(primType, missing)` then one `Draw`/`DrawIndexed(buffers,
  offsets, strides, ...)`; missing attributes take the pipeline's current values (how: the pipeline's business).

## Sun (`mtlsun.mm` = vksun.cpp on Metal; vulkan.md describes the design and every `SHAR_SUN_*` switch)
- Same settings, bookkeeping, map, sky grid, shader code and log lines as Vulkan: `shadows=off|low|high`, `SHAR_SUN`,
  F9, the game's suppression (interiors, front end), "no ray queries: low sun shadows only" from the core when the
  device has none (or `SHAR_SUN_RT=0`). The CPU side of mtlsun.mm is vksun.cpp's text (pvk -> pmtl): keep in step.
- Low: `RasterRows` is a depth-only pass (Depth32Float 2048x512, vertex function built with `flipVertexY`) per chunk,
  then a compute copy written in MSL (`depth2d` read; the GLSL one samples depth as colour). Static `skipfe l1`
  start next to Vulkan Low: the same picture.
- High: bottom levels out of heaps (32 MB, tracked; `NewStructure`), instances name them by `gpuResourceID`
  (`MTLIndirectInstanceAccelerationStructureDescriptor`, count in a buffer, made once for 16384). A pass that traces
  calls `pmtlSunUse` (useHeaps) once; the bake/sky compute and the build encoders too. Builds are queued
  (`QueueBuild`) and encoded in `pmtlSunEndFrame` on the upload command buffer: builds and refits, both top levels,
  then one compute encoder (bake, sky), then the cover copy on the upload blit. Skins refit
  (`refitAccelerationStructure`) between pmtlFrames structures as Vulkan's updates. An empty top level that is
  empty already is not built again (off, Low, front end).
- GL_EXT_ray_query and the quad swaps go through SPIRV-Cross as they are (`intersection_query`, `quad_shuffle_xor`,
  `gl_SubgroupInvocationID` = `thread_index_in_simdgroup`): nothing hand-written but the depth copy.
- Apple GPU facts found (M4, macOS 27), each with a harness in scratch (`sun/h/`):
  - A fragment function that holds ray tracing code (intersection query, intersector, or one behind a visible
    function table) is run for every sample of a multisampled target, traced or not: 4x the shading at 4x
    (`ms2.mm`, `ms3.mm`). In the game High at 4x took 115 ms a frame, and Low with the ray programs 14 ms against 2.
    Hence: the programs hold the rays only while the setting is High (`pmtlSunRays` = device and `shadows=high`;
    `pmtlPipeline::RebuildSunPrograms` at the next frame when it changes, custom GLSL programs from their kept
    source), and with it the core makes the targets single-sampled ("PDDI: anti-aliasing off while Shadows is
    High ..."; the setting is kept and returns with Low or Off).
  - Some rays whose candidates are turned down (alpha-tested casters) never end: `next()` went on past 10^6 turns
    and the command buffer failed as a GPU hang. Not reproduced outside the game (`rq*.mm`: stacked quads,
    degenerate/NaN triangles and rays, singular instance matrices all end), and the pixels are not ones that
    show. The candidate loops are bounded at 64 (glshaders.cpp under `PMTL`, which mtlpipeline defines; the bake and
    sky sources in mtlsun.mm). 4 against 256 changed the frame by ~2.5 ms: they are not rare.
  - Bottom and top level builds in one encoder are fine; so are indirect instances over heap structures.
- High's speed, found and fixed (`skipfe l1` standing still, 800x600, single-sampled, GPU time of the frame's command
  buffer with `SHAR_MTL_GPU_LOG=1`, uncapped: 31.5 ms before, 4.5 after; Low 1.9 -> 1.5). Two causes:
  - The world's top level. The world's casters are the game's draws, batched by material: 172 instances at the
    Simpsons' house, 23 of them over 300 m across, lying over one another, so a ray went down into dozens of bottom
    levels whatever its length (5 cm rays cost the same; leaving out the instances over 60 m: 31 -> 14 ms; the same
    rays into the draws' scene: 10). Now `MergeWorld`: the world's instances built into one bottom level, a geometry
    each with its transform (the casters keep their build input for it, `Blas::input`), made again every
    `kMergeFrames` while instances come and at once when one goes; the ones not in it yet stay instances beside it.
    A hit's caster comes through a table in `sunGeometry` (`SUN_ID`, the merged instance's user id =
    `kMergedId | offset`). 31.5 -> 12.5 ms.
  - Overdraw. Every program's fragment function could `discard` (the alpha test in `FinishFragment`), so Apple's
    GPU shaded each fragment as drawn, hidden later or not, rays and all. Now each GLSL program also has
    `fragmentSolid`, the same source with the prelude's discards defined away, used when the alpha test cannot fail
    (`KEY_SOLID`): hidden surface removal then shades a pixel once. 12.5 -> 4.5 ms.
  - 1600x1000, High, `demo l1`/`l4`/`l7`: 7-11 ms of GPU a frame, 1 frame in ~900 over 20 ms. Standing still at the
    house: High 14.2, Low 3.9.
  - Anti-aliasing in High: the split (`pmtlCore::SunSplit`, on when Shadows is High and anti-aliasing is asked for;
    `SHAR_SUN_SPLIT=0`: the old way). A function with ray code runs per sample, so the materials do not trace: the
    programs are built as Low's (the map alone) and a receiver seen by the world's camera (`uSun.x` + 4) writes three
    targets, all multisampled: the colour in full shade, what full sun adds (`fragSun`, same blend as the colour so
    what is drawn over it later hides its share) and its position from the camera + kind (`fragGeo`, RGBA32F with the face packed in w: half floats and a face from the neighbours left rows of dark dots, written
    by those receivers only). `ResolveTarget` then runs one pass into the resolved colour (`pmtlPipeline::SunMask`,
    glshaders.cpp's sun code under `PMTL_MASK` with a screen triangle): a receiver a pixel (the first sample that has
    one), its face from the neighbours' positions, map and rays as before (no quad sharing), and adds the samples'
    mean of `fragSun` times the share that gets through. Receivers of other cameras get the map alone.
    800x600 4x, `skipfe l1`: 2.6 ms (inline single-sampled: 4.5). 1600x1000 4x, `demo l1`/`l4`/`l7`: 11-14 ms.
    Checked: picture next to the inline one, F9 off/low/high and two resizes with `MTL_DEBUG_LAYER=1`,
    `MTL_SHADER_VALIDATION=1` on `skipfe l1`. Known limits: one shadow value a pixel (an edge between two receivers
    takes one's), `fragSun` is RGBA8 (a sun darker than the shade would clamp), refraction's screen copy is taken
    before the sun is added, a SPIR-V material writes neither extra target, blends that multiply are not followed.
  - With `SHAR_SUN_SPLIT=0`, or no multisampling, High is single-sampled and mtlpost.mm ends the scene stage with
    the packs' `fxaa.glsl` while the setting is on (the pack's own, else `../vanilla-pack/post/fxaa.glsl`).
  - Still open: the 64-candidate bound, High's memory (not measured again; the kept build inputs add to it).
- Before that, for the record: High was slow and the cause was not found. `skipfe l1` standing still, 800x600, single-sampled, uncapped: Low 2 ms,
  High 18-20 ms. With both scenes empty 4.2 ms; no rays past 1 m (`SHAR_SUN_FAR=1`) 4.3; draws' scene empty and
  the world's full 17.8 (12 with `SHAR_SUN_SOFT=0`); 3 m rays (`SHAR_SUN_REACH=3`) 17; `SHAR_SUN_BAKE=0
  SHAR_SUN_SOFT=0` (one ray a pixel through everything) 15; `SHAR_SUN_QUAD=0` 80; `SHAR_SUN_SKY=0` -1.6. So it is
  per ray, not per metre, and comes with the world's scene having something in it, though the Low debug view
  (`SHAR_SUN=low SHAR_SUN_DEBUG=1`) shows only thin edges asking for world rays. A harness traces 10^6 simple rays
  in 0.4 ms. Not tried: counting the world rays per pixel, `MTLAccelerationStructureUsagePreferFastIntersection`
  (macOS 26), tracing in a compute pass from the resolved depth (a screen-space mask would also give anti-aliasing
  back).
- Frame times, `skipfe demo l1`, 800x600, soft-pack, `SHAR_VSYNC=0 SHAR_FPS_CAP=1000`, frames per 5 s: no
  anti-aliasing: off ~3150, Low ~3200, High ~290. 4x: off ~3200, Low ~2700, High ~290 (single-sampled). Vulkan 4x:
  off ~2750, Low ~2300. Capped at 60: Low 299 of 300 in 9-20 ms, High ~280 frames (20-65 of them 21-50 ms).
- Checked by screenshot, `MTL_DEBUG_LAYER=1` silent, exit 0: `demo l1`-`l7` Low at 4x next to Vulkan Low, High at
  the 4x setting, Low and High with `antialiasing=0` on l1/l4/l7. High: the world's shadows as Low's, cars and
  characters cast, the game's blobs gone.
- Also run: F9 low -> high -> off -> low -> high in `skipfe l1` (`SHAR_KEYPRESS_SCRIPT="F9@30000,..."`: the window's
  keys; `SHAR_KEY_SCRIPT` is the game's input only), each step the right picture, programs and targets remade without
  a validation message; ini `shadows=high` and `off`; the Kwik-E-Mart interior with High ("suppressed", no shadows,
  blob back); `SHAR_SUN_RT=0` (Low, the "no ray queries" line); `SHAR_SUN_SKY_DEBUG=1` in `demo l2` (the grid is
  baked); Options > Graphics: Renderer cycles Vulkan, Metal, OpenGL, and Metal chosen under Vulkan writes
  `renderer=metal`, which the next start takes. `MTL_SHADER_VALIDATION=1` silent on boot, default `demo l1`,
  toon-pack Low l3, vanilla-pack High l7, `shaders=no` High l1. GL and Vulkan `demo l1` draw as before.
- With ini `shadows=high` the programs are built twice at start (the ini is read after the pipeline is made).

## Selection and dispatch
- `linuxplatform_sdl.cpp` `WantedRenderer` (was WantVulkan) -> `CreateGameWindow(RENDERER_*)` (`SDL_WINDOW_METAL`)
  -> `pmtlStart`; failure: Vulkan, then GL. `Win32Platform::RENDERER_METAL` is the enum's third value everywhere;
  `NUM_RENDERERS` (the menu's rows: OpenGL, Vulkan, Metal) counts it on Apple builds only. The row shows the stored
  setting, not `SHAR_RENDERER`.
- p3d `platform.cpp`: `pddiCreateMetal` by window flag. GL files: `pglPostProcessScene`, `pglSetAntialiasing`,
  `pglSetTextureFiltering`, `pglRecaptureScreen`, `pglSetMaterialName` reach `pmtl*`.
- Sun: the game calls `pvkSun*` (vksun.cpp); under `__APPLE__` setters are passed on to `pmtlSun*` always, queries
  (`On`, `RaysOn`, `Quality`, `Toggle`, `Cover`) go to Metal's when `pmtlActive()`.

## Build
- `CMakeLists.txt` edited by hand (the .vcxproj files are not on this branch); same rules in `gen_cmake.py`:
  OBJCXX language + flags, `mtl/*.mm` into pddigl, SPIRV-Cross into shar_glslang, frameworks Metal, QuartzCore,
  CoreGraphics, Foundation; all under `if(APPLE)`.
- One file, syntax only (repo root):
  `F=libs/pure3d/pddi/mtl/mtltex.mm; eval "$(python3 -c "import json,sys;print(next(e['command'] for e in json.load(open('build-macos/compile_commands.json')) if e['file'].endswith(sys.argv[1])).split(' -o ')[0])" $F) -fsyntax-only $F"`
- Checks as macos.md: `nm -u build-macos/libpddigl.a` shows no `__Znwm`/`__ZdlPv` (only `_pddi_heap_*`).

## Testing
- As testing.md / vulkan.md, own run dir (`SHAR_RUN`), `SHAR_NO_AUDIO=1 SHAR_QUIT_AT=ms SHAR_SHOT_EVERY=s`. `demo l1`
  reaches the level at ~15-20 s; earlier shots are the (black) loading screen.
- `MTL_DEBUG_LAYER=1` API validation, `MTL_SHADER_VALIDATION=1` GPU-side checks. Reference: same run with
  `SHAR_RENDERER=vulkan`.

## Decided in pipeline / tex / con / post
- Front face counter-clockwise, checked with a culled draw. Fill mode is encoder state (not in the pipeline key);
  wire = lines, point = solid. An empty scissor skips the draw.
- Missing vertex attributes: `MTLVertexStepFunctionConstant` reading the current values from the ring; present ones
  use `MTLBufferLayoutStrideDynamic` (`setVertexBuffer:offset:attributeStride:atIndex:`), hence macOS 14 at least
  (`pmtlPipeline::Init` refuses below).
- Multisampled pass ended before the resolve (`EndRendering` with MSAA on: `CaptureScreen`, the sun's passes): ends
  with StoreAndMultisampleResolve. The pass carries resolve textures and Metal's validation aborts on a plain Store.
- Pipeline compile stutter: `mtlpipelines.list` in the working directory keeps the built-in programs' state keys;
  `Init` compiles them asynchronously so the later creation hits Metal's own cache. `SHAR_MTL_PIPELINE_CACHE=0`
  turns it off. No MTLBinaryArchive.
- Prim buffers rewritten every frame (CPU-skinned characters, shadow volumes) live in the transient ring for that
  frame; others get their own shared buffer. To rule the ring out: `rewritten = false` in `pmtlPrimBuffer::Upload`.
- Textures: private, ShaderRead only; BGRA8 gets `generateMipmapsForTexture` on the upload blit, BC1-3 level 0 only
  (sizes below a block are accepted). A failed `Prepare` returns nil (white texture) and retries on the next use.
- Post: each program has two pipeline states (`flipVertexY` for pass images, plain for the last pass into the
  scene). Resolved depth is read as `depth2d` by a hand-written MSL copy into R32F; `uDepthMS` is the multisampled
  depth texture bound as `texture2d_ms<float>`. Blits cannot flip: the frame reaches `uOriginal` through a drawn pass.
- Strip index 0xFFFF restarts the strip (Vulkan/GL draw vertex 65535): reported by `SetIndices`, not worked around.
- Standalone harnesses (scratch, not in the repo; rebuild from the sources there): pipeline `pipe/harness.mm`, post
  `post/test.mm` (`posttest <pack> <out.bmp> <samples> [frames] [reload]`), texture upload `tex/up.mm`.

## Open
- High with anti-aliasing: not yet through a long session, mods or every level (see "Sun": the split).
- Sun, not run: `SHAR_SUN_RT=0` on this device beyond a frame-time run, a device without ray tracing, mods'
  casters, `SHAR_SUN_LOG=2`.
- Transient ring: 16 chunks per frame; a frame needing more (many first-use textures) leaves textures white for
  that frame, reported once on stderr. Never seen, five level loads in a row included. Chunks are never given back.
- Not run: mods, the mod-only refraction shader, the Metal -> Vulkan fallback (nothing here makes `pmtlStart`
  fail), anisotropy changes mid-run (no menu row), exclusive fullscreen and borderless, the Linux build.
- Options > Graphics shows the stored `renderer=`, not `SHAR_RENDERER`. On Linux `renderer=metal` in the ini runs
  OpenGL (as any unknown name did), the row shows OpenGL, and the ini keeps `metal` until the row is changed.
- `pmtlCore::PushRetired` reads `serial` on loader threads without a lock (one frame stale at worst, which its
  `+ 1` covers).
- Intel Macs untested (private textures and `uniformAlignment` 256 are meant to cover them).
- `package_macos.sh`/CI not touched (no new dylib: SPIRV-Cross is inside libshar_glslang).
- `pmtlCore` is never shut down, as the Vulkan core.
- Minimise only tested through `miniaturize:` from a test dylib, not the window button.

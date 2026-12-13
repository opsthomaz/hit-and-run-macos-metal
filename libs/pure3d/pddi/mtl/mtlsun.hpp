// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: the sun on the Metal renderer (as vk/vksun.hpp: the same design, settings and shader code)
//=============================================================================

// What the sun is and how it is made: vk/vksun.hpp. Here ray queries are Metal's intersection queries
// (GL_EXT_ray_query -> SPIRV-Cross -> intersection_query, MSL 2.4; pmtlCore::rayQuery), the scenes are
// MTLAccelerationStructure objects and the bake and sky passes are compute functions (shar_spirv_compile stage 2 ->
// pmtlCore::NewFunction). How the GPU side differs from the Vulkan renderer's: mtlsun.mm.
//
// The game calls the Vulkan renderer's names (pvkSunOn, pvkSunSetLevel, ...: vk/vksun.cpp); with the Metal renderer
// running those hand over to the functions here (setters are passed on always, so settings made before the renderer
// starts are known to both).

#ifndef _MTLSUN_HPP_
#define _MTLSUN_HPP_

#include <pddi/mtl/mtlcore.hpp>

class pmtlTexture;

bool pmtlSunWanted();            // not SHAR_SUN=0: programs are built with the sun's code
bool pmtlSunWantRays();          // ... and the device is made with ray queries where it has them (not SHAR_SUN_RT=0)
bool pmtlSunReady();             // wanted, on a Metal device: programs are built with the sun's code
// ray queries on the device and the setting High: the programs are built with the rays (PVK_SUN_RAYS). Not as the
// Vulkan renderer's (the device alone): the pipeline builds the programs again when this changes (mtlsun.mm)
bool pmtlSunRays();
bool pmtlSunPrepare();           // the buffers (and scenes) made; false when they cannot be
bool pmtlSunOn();                // shading with it now (the setting, low or high)
bool pmtlSunRaysOn();            // high: ray traced, lit things (cars, characters) cast too
void pmtlSunToggle();            // F9: off, low, high
// the setting (Options > Graphics Shadows, simpsons.ini shadows=; off by default): 0 off, 1 low, 2 high (low on a
// device without ray queries)
void pmtlSunSetQuality(int quality);
int pmtlSunQuality();
void pmtlSunSetSuppressed(bool suppressed);  // the game's, each frame: off whatever the setting (interiors, front end)

// p3d's camera (row vectors, translation in row 3)
void pmtlSetViewMatrix(const float* cameraToWorld);
// the pipeline's projection, read when the camera is set: draws with another projection (the HUD's 3D radar, drawn
// with the world's camera matrix still loaded) are not in the world (pmtlSunInView)
void pmtlSunSetProjectionSource(const float* projection);
bool pmtlSunInView(const float* projection);
// GL eye space -> world (row vectors), and a counter that changes with it or with the sun's settings
const float* pmtlSunEyeToWorld();
const float* pmtlSunWorldEye();          // the world's camera this frame (the first a caster was drawn with)
bool pmtlSunWorldCamera();               // the camera now set is that one
unsigned pmtlSunVersion();
// towards the sun, world space; levels: shadow, sunlit (pre-lit draws), shadow (lit draws); soft: tangent of the
// sun disc's radius (penumbra), rays per pixel; range: full rays to (one at twice it), no shadow past (0: everywhere),
// ray length, metres
void pmtlSunParameters(float* direction, float* levels, float* soft, float* range);
// the sunlight's and the shade's tints (luminance 1) for the sun's height and the level
void pmtlSunColours(float* sun, float* shade);

// the level being played (RenderEnums::LevelEnum: 0 = level 1), for its sun's height
void pmtlSunSetLevel(int level);
// where the sky's painted sun is (world space, towards it; NULL: none): the lens flare's or the moon's place
void pmtlSunSetSkyDirection(const float* direction);

// a directional light the pipeline set (eye space, towards the light), for picking the sun
void pmtlSunNoteLight(const float* eyeDirection, const float* colour);

// a draw that casts: its prim buffer's positions, UVs (may be NULL) and triangles (strip: a triangle strip), the
// draw's GL model-view matrix; keep: may stay in the scene out of view (static world). alphaTexture: alpha-tested
// with that texture (pddiCompareMode alphaCompare, alphaRef), else NULL. *id is the prim buffer's (0 until it has
// one); version changes when its contents do.
void pmtlSunAddCaster(unsigned* id, unsigned version, const float* positions, const float* uvs, unsigned vertexCount,
                     const unsigned short* indices, unsigned count, bool strip, const float* modelView, bool keep,
                     pmtlTexture* alphaTexture, int alphaCompare, float alphaRef);
void pmtlSunForget(unsigned id);     // the prim buffer is gone (any thread)
// the material of the prim buffer about to be drawn (SHAR_SUN_LOG=2 names each caster as it is built)
void pmtlSunDrawing(const char* material, const char* file);
void pmtlSunForgetTexture(pmtlTexture* texture);  // any thread

// the alpha-tested casters' table, the masks and their geometry, the baked map (storage buffers for the programs,
// bindings 6-9: four references, each bound whole)
bool pmtlSunBuffers(pmtlBufferRef* buffers);
// the baked map (SHAR_SUN_BAKE, on by default): the static world's shadow, as heights towards the sun of the first
// surface on each texel of planes facing it round the camera (vksun.cpp). windows: per level, the texels baked (x0,
// y0, x1, y1, ends past); info: level 0's texel (m), texels across a level, 1 when the map is used (0: every shadow
// ray traced per pixel through the whole scene), 1 when it is all there is (low: no rays)
void pmtlSunMap(float* windows, float* info);
// the sky grid (high, with the map; SHAR_SUN_SKY): x its cell (m; 0 none), shadow from none where a surface sees y of
// the sky to full at z; w: debug view (the openness)
void pmtlSunSky(float* sky);
// the game's blob shadows under cover (high): how covered the ground at p is (the sky grid's, as the draws' shade
// takes it: 0 open, 1 no sun shade), a few frames late; 0 without the grid or until known
float pmtlSunCover(const float* p);

// the scene the frame's draws trace (built by pmtlSunEndFrame, before them): with the map, only what is not in it
// (cars, characters, moving things, static ones not baked yet). None without ray queries; empty in low.
#ifdef __OBJC__
id<MTLAccelerationStructure> pmtlSunScene();
// with the map, the static world (traced where the map cannot draw an edge); else the draws' scene
id<MTLAccelerationStructure> pmtlSunWorldScene();
// before a pass's first draw that traces: the scenes name the casters' structures by id, so the pass is told where
// they live
void pmtlSunUse(id<MTLRenderCommandEncoder> encoder);
#endif
void pmtlSunEndFrame();
void pmtlSunShutdown();

// smooth normals for a prim buffer without them: per vertex, the area-weighted sum of the faces at its position
// that are within a crease angle of its own
void pmtlSunSmoothNormals(const float* positions, unsigned vertexCount, const unsigned short* indices, unsigned count,
                         bool strip, float* normals);

#endif

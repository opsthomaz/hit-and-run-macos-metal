// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: the sun on the Metal renderer (see mtlsun.hpp)
//=============================================================================

// vk/vksun.cpp on Metal: the settings, the casters' bookkeeping, the map and the shaders are the Vulkan renderer's
// (keep in step); what differs is how the GPU is driven:
// - Structures: bottom levels are MTLAccelerationStructure objects out of heaps (the instances name them by resource
//   id, so a draw makes them usable with one useHeaps call instead of naming thousands), top levels are built from
//   indirect instance descriptors with the count in a buffer (made once, built every frame).
// - Builds are queued where the Vulkan renderer records them and encoded together by pmtlSunEndFrame, in the upload
//   command buffer (one encoder; the inputs are read when it runs, as there).
// - No barriers: the upload command buffer is committed before the frame's, and Metal orders what touches the same
//   buffer or heap.
// - The bake, sky and raster passes are the same GLSL through SPIR-V; the copy of the rasterised depth is written in
//   Metal Shading Language (a depth texture is read as depth2d).
// - Ray tracing code in a fragment function costs every draw on Apple GPUs, traced or not (it is run for every
//   sample of a multisampled target): the programs hold it only while the setting is High (pmtlSunRays), and the
//   core then draws single-sampled (mtlcore.mm CreateTargets).
// - Some rays whose candidates are turned down (alpha-tested casters) never end on Apple GPUs: the candidates of a
//   ray are counted (glshaders.cpp PMTL, the bake and sky sources here).

#include <pddi/mtl/mtlsun.hpp>
#include <pddi/mtl/mtltex.hpp>
#include <shar_glslang.h>

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const int kMaxInstances = 16384;
static const unsigned kKeepMs = 10000;          // a static instance out of view stays this long
static const float kHugeSize = 1500.0f;         // a caster bigger than this (sky dome) never casts
static const unsigned kMaxBuildsPerFrame = 96;
static const unsigned kMaxCasterIds = 65536;    // alpha-tested casters need an id below this (the table's size)
static const int kMaskSize = 64;                // texels across an alpha mask
static const int kMaxMasks = 1024;
static const unsigned kGeometryWords = 8 * 1024 * 1024;  // alpha-tested casters' UVs and triangles (32 MB)
static const int kMapSize = 2048;               // texels across a level of the baked map (a power of two)
static const int kMapLevels = 4;
static const unsigned kWorldKeepMs = 600000;    // a baked caster not drawn for this long leaves the world's scene
static const unsigned kMissingFrames = 30;      // ... or when it is in view, near, and not drawn for this many frames
static const float kMissingRange = 60.0f;
static const unsigned kWorldStreak = 30;        // frames running with the same transform before it is baked
static const unsigned kLowWorldStreak = 8;      // low: nothing else casts meanwhile
// the sky grid (high): how open to the sky each cell round the camera is, after the map in s_mapBuffer as (open,
// key) floats; glshaders.cpp's SunSkyOpen has the same sizes
static const int kSkyCells[3] = { 128, 32, 128 };  // across x, y, z (powers of two)
static const unsigned kSkyCount = 128 * 32 * 128;
static const size_t kMapBytes = (size_t)kMapLevels * kMapSize * kMapSize * 4;

static int s_wanted = -1;
static bool s_wantRays = true;     // SHAR_SUN_RT=0: the device made without ray queries (Low only, as on an iGPU)
static int s_quality = 1;          // Options > Graphics Shadows (simpsons.ini shadows=; low by default), F9,
                                   // SHAR_SUN=0/1/low: 0 off, 1 low (the map rasterised), 2 high (ray traced; low
                                   // without ray queries)
static bool s_suppressed = false;  // the game's: no sun here (interiors, the front end; pmtlSunSetSuppressed)
static bool s_scenesFailed = false;    // the buffers or scenes could not be made: no sun
static int s_casterMode = 0;       // what the casters were built for (1 meshes, 2 acceleration structures)
static float s_eyeToWorld[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
static unsigned s_version = 1;
static float s_direction[3] = { 0.36f, 0.80f, 0.48f };
static bool s_fixedDirection = false;
static float s_levels[3] = { 0.68f, 1.22f, 0.7f };
static float s_softDegrees = 0.3f;      // the sun disc's radius: about the real sun's (0.27)
static float s_rays = 8.0f;
static float s_range[3] = { 80.0f, 320.0f, 150.0f };   // full rays to (one at twice it), no shadow past, ray length
static int s_bake = 1;                  // SHAR_SUN_BAKE=0: every shadow ray traced per pixel
static float s_mapTexel = 0.04f;        // SHAR_SUN_TEXEL: the baked map's level 0 texel (m); each level doubles it
static unsigned s_bakeBudget = 4000000;    // SHAR_SUN_BAKE_BUDGET: texels baked a frame
// SHAR_SUN_SKY=lo,hi (0 off): no shadow where a surface sees lo of the sky or less (under a roof: its colours were lit
// without the sun), full from hi; x: the grid's cell (SHAR_SUN_SKY_CELL, m), w: SHAR_SUN_SKY_DEBUG
static float s_skyGrid[4] = { 2.0f, 0.15f, 0.5f, 0.0f };
static int s_skyRays = 24;              // SHAR_SUN_SKY_RAYS: per cell
static float s_skyReach = 60.0f;        // SHAR_SUN_SKY_REACH: their length (m)
static unsigned s_skyBudget = 4096;     // SHAR_SUN_SKY_BUDGET: cells baked again a frame (world streamed in since), on
                                        // top of those new to the window
static const float* s_projectionSource;
static float s_viewProjection[16];
static bool s_viewProjectionSet = false;
// the world's camera: the one the last caster was drawn with (the frame's last camera can be another view's, the HUD
// radar's 150 m up): the map is placed round it, its baked casters checked against its view
static float s_worldEye[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
static float s_worldProjection[16];
static unsigned s_notInView;
static bool s_log = false;
static int s_logLevel = 0;
static int s_debug = 0;            // SHAR_SUN_DEBUG=1: shadowed pixels show the caster's id (red low, green high byte)
static const char* s_drawingMaterial = "-";
static const char* s_drawingFile = "-";

// the sun's height per level, degrees (0: as it is), the compass direction kept. Tuned per map; the levels' own
// (SHAR_SUN_ELEVATION=0, SHAR_SUN_LOG=1): L1 14.2, L2 30, L3 1.7, L4 19.4, L5 30, L6 9.9, L7 20.
static const float kLevelElevation[] = {
    35.0f,  // L1: the sky's sun (lens flare)
    50.0f,  // L2: the key light (no sun in the sky)
    10.0f,  // L3: the sky's sunset sun
    19.4f,  // L4: the sky's moon (MoonShape)
    30.0f,  // L5: the key light
    15.0f,  // L6: the sky's moon (sunset_bb_bbgShape billboards)
    20.0f,  // L7: the sky's moon (MoonShape)
};
static int s_level = -1;
static float s_elevation = -1.0f;      // SHAR_SUN_ELEVATION: every level

// the light's colour by the sun's height: warm low, near white high; the shade a little blue (sky light). Night
// levels (the moon) cool both. Luminance kept at 1 (the levels set the brightness). SHAR_SUN_TINT: strength (0 off),
// SHAR_SUN_COLOUR / SHAR_SUN_SHADE_COLOUR=r,g,b: fixed tints (normalised the same)
static const bool kLevelNight[] = { false, false, false, true, false, true, true };
static float s_tint = 1.0f;
static float s_fixedSunColour[3], s_fixedShadeColour[3];
static bool s_sunColourFixed = false, s_shadeColourFixed = false;

// the sky's painted sun (the level's lens flare, LensFlareDSG): the compass direction when there is one, else the
// game's key light (L1: ~85 degrees round from the sky's sun, behind the Simpsons' house)
static bool s_sky = false;
static float s_skyDirection[3];

// the frame's strongest directional light (world space)
static float s_bestLight = 0.0f;
static float s_bestDirection[3];

static float EnvFloat(const char* name, float fallback)
{
    const char* e = getenv(name);
    return e && e[0] ? (float)atof(e) : fallback;
}

static void Normalise(float* v)
{
    float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if(l > 0.0f)
    {
        v[0] /= l;
        v[1] /= l;
        v[2] /= l;
    }
}

bool pmtlSunWanted()
{
    if(s_wanted < 0)
    {
        const char* e = getenv("SHAR_SUN");
        s_wanted = !e || e[0] != '0';      // ray queries on the device unless SHAR_SUN=0 (the menu can turn it on)
        if(e && (e[0] == '1' || e[0] == 'h'))
            s_quality = 2;
        else if(e && e[0] == 'l')
            s_quality = 1;
        else if(e)
            s_quality = 0;
        const char* rt = getenv("SHAR_SUN_RT");
        s_wantRays = !(rt && rt[0] == '0');
        s_levels[0] = EnvFloat("SHAR_SUN_SHADOW", s_levels[0]);
        s_levels[1] = EnvFloat("SHAR_SUN_LIGHT", s_levels[1]);
        s_levels[2] = EnvFloat("SHAR_SUN_LIT_SHADOW", s_levels[2]);
        const char* d = getenv("SHAR_SUN_DIR");
        if(d && sscanf(d, "%f,%f,%f", &s_direction[0], &s_direction[1], &s_direction[2]) == 3)
        {
            Normalise(s_direction);
            s_fixedDirection = true;
        }
        s_elevation = EnvFloat("SHAR_SUN_ELEVATION", -1.0f);
        s_tint = EnvFloat("SHAR_SUN_TINT", s_tint);
        const char* sc = getenv("SHAR_SUN_COLOUR");
        s_sunColourFixed = sc && sscanf(sc, "%f,%f,%f", &s_fixedSunColour[0], &s_fixedSunColour[1],
                                        &s_fixedSunColour[2]) == 3;
        const char* hc = getenv("SHAR_SUN_SHADE_COLOUR");
        s_shadeColourFixed = hc && sscanf(hc, "%f,%f,%f", &s_fixedShadeColour[0], &s_fixedShadeColour[1],
                                          &s_fixedShadeColour[2]) == 3;
        s_softDegrees = EnvFloat("SHAR_SUN_SOFT", s_softDegrees);
        s_rays = EnvFloat("SHAR_SUN_RAYS", s_rays);
        s_rays = s_rays < 1.0f ? 1.0f : s_rays > 32.0f ? 32.0f : floorf(s_rays);
        s_range[0] = EnvFloat("SHAR_SUN_NEAR", s_range[0]);
        s_range[1] = EnvFloat("SHAR_SUN_FAR", s_range[1]);
        s_range[2] = EnvFloat("SHAR_SUN_REACH", s_range[2]);
        s_range[2] = s_range[2] < 1.0f ? 1.0f : s_range[2];
        const char* bake = getenv("SHAR_SUN_BAKE");
        s_bake = bake && bake[0] == '0' ? 0 : 1;
        s_mapTexel = EnvFloat("SHAR_SUN_TEXEL", s_mapTexel);
        s_mapTexel = s_mapTexel < 0.01f ? 0.01f : s_mapTexel;
        float budget = EnvFloat("SHAR_SUN_BAKE_BUDGET", (float)s_bakeBudget);
        s_bakeBudget = budget < 4096.0f ? 4096u : (unsigned)budget;
        const char* l = getenv("SHAR_SUN_LOG");
        s_logLevel = l ? atoi(l) : 0;
        s_log = s_logLevel > 0;
        const char* sky = getenv("SHAR_SUN_SKY");
        if(sky && sky[0] == '0' && !sky[1])
            s_skyGrid[0] = 0.0f;
        else if(sky)
            sscanf(sky, "%f,%f", &s_skyGrid[1], &s_skyGrid[2]);
        if(s_skyGrid[0] > 0.0f)
            s_skyGrid[0] = EnvFloat("SHAR_SUN_SKY_CELL", s_skyGrid[0]);
        s_skyGrid[0] = s_skyGrid[0] < 0.0f ? 0.0f : s_skyGrid[0];
        s_skyGrid[2] = s_skyGrid[2] > s_skyGrid[1] + 0.01f ? s_skyGrid[2] : s_skyGrid[1] + 0.01f;
        s_skyGrid[3] = EnvFloat("SHAR_SUN_SKY_DEBUG", 0.0f);
        s_skyRays = (int)EnvFloat("SHAR_SUN_SKY_RAYS", (float)s_skyRays);
        s_skyRays = s_skyRays < 1 ? 1 : s_skyRays > 256 ? 256 : s_skyRays;
        s_skyReach = EnvFloat("SHAR_SUN_SKY_REACH", s_skyReach);
        float skyBudget = EnvFloat("SHAR_SUN_SKY_BUDGET", (float)s_skyBudget);
        s_skyBudget = skyBudget < 64.0f ? 64u : skyBudget > (float)kSkyCount ? kSkyCount : (unsigned)skyBudget;
        const char* dbg = getenv("SHAR_SUN_DEBUG");
        s_debug = dbg ? atoi(dbg) : 0;
    }
    return s_wanted > 0;
}

void pmtlSunSetLevel(int level)
{
    if(level != s_level)
        s_version++;        // the tints
    s_level = level;
}

void pmtlSunSetSkyDirection(const float* direction)
{
    s_sky = direction && direction[1] > 0.0f;
    if(!s_sky)
        return;
    memcpy(s_skyDirection, direction, sizeof(s_skyDirection));
    Normalise(s_skyDirection);
    if(pmtlSunWanted() && s_log)
        fprintf(stderr, "PDDI sun: sky's sun %.3f %.3f %.3f (%.1f degrees up)\n", s_skyDirection[0], s_skyDirection[1],
                s_skyDirection[2], asinf(s_skyDirection[1]) * 180.0f / 3.14159265f);
}

// the sun raised (or lowered) to the level's height, the compass direction kept
static void Elevate(float* d)
{
    pmtlSunWanted();
    float elevation = s_elevation >= 0.0f ? s_elevation :
                      s_level >= 0 && s_level < (int)(sizeof(kLevelElevation) / sizeof(kLevelElevation[0])) ?
                      kLevelElevation[s_level] : 0.0f;
    float horizontal = sqrtf(d[0] * d[0] + d[2] * d[2]);
    if(elevation <= 0.0f || horizontal < 1e-4f)
        return;
    float e = elevation * 3.14159265f / 180.0f;
    d[0] = d[0] / horizontal * cosf(e);
    d[2] = d[2] / horizontal * cosf(e);
    d[1] = sinf(e);
}

bool pmtlSunWantRays()
{
    return pmtlSunWanted() && s_wantRays;
}

bool pmtlSunReady()
{
    return g_pmtl && pmtlSunWanted() && !s_scenesFailed;
}

// Not the Vulkan renderer's (the device's): the programs hold the rays only while the setting is High, and the
// pipeline builds them again when this changes (mtlpipeline.mm RebuildSunPrograms: ray tracing code in a fragment
// function is paid for by every draw on Apple GPUs, traced or not)
bool pmtlSunRays()
{
    return pmtlSunReady() && g_pmtl->rayQuery && s_quality >= 2;
}

// what shades now: 0 off, 1 the map rasterised, 2 rays
static int Mode()
{
    if(!pmtlSunReady() || s_quality == 0 || s_suppressed)
        return 0;
    return s_quality >= 2 && g_pmtl->rayQuery ? 2 : 1;
}

bool pmtlSunOn()
{
    return Mode() > 0;
}

bool pmtlSunRaysOn()
{
    return Mode() == 2;
}

void pmtlSunSetQuality(int quality)
{
    quality = quality < 0 ? 0 : quality > 2 ? 2 : quality;
    if(quality != s_quality)
        s_version++;
    s_quality = quality;
}

void pmtlSunSetSuppressed(bool suppressed)
{
    if(suppressed == s_suppressed)
        return;
    s_version++;
    s_suppressed = suppressed;
    if(s_log)
        fprintf(stderr, "PDDI sun: %s\n", suppressed ? "suppressed (interior or front end)" : "back");
}

int pmtlSunQuality()
{
    return s_quality;
}

void pmtlSunToggle()
{
    if(!pmtlSunReady())
        return;
    // off, low, high (without ray queries: off, low)
    s_quality = s_quality == 0 ? 1 : s_quality == 1 && g_pmtl->rayQuery ? 2 : 0;
    s_version++;
    static const char* const kNames[3] = { "off", "low", "high" };
    fprintf(stderr, "PDDI: sun %s\n", kNames[s_quality]);
}

// GL eye space is p3d's camera space with z negated: eye -> world = diag(1, 1, -1, 1) * cameraToWorld
void pmtlSunSetProjectionSource(const float* projection)
{
    s_projectionSource = projection;
}

bool pmtlSunInView(const float* projection)
{
    bool in = !s_viewProjectionSet || memcmp(projection, s_viewProjection, sizeof(s_viewProjection)) == 0;
    s_notInView += !in;
    return in;
}

void pmtlSetViewMatrix(const float* cameraToWorld)
{
    if(s_projectionSource)
    {
        memcpy(s_viewProjection, s_projectionSource, sizeof(s_viewProjection));
        s_viewProjectionSet = true;
    }
    float m[16];
    memcpy(m, cameraToWorld, sizeof(m));
    m[8] = -m[8];
    m[9] = -m[9];
    m[10] = -m[10];
    m[11] = -m[11];
    if(memcmp(m, s_eyeToWorld, sizeof(m)) == 0)
        return;
    memcpy(s_eyeToWorld, m, sizeof(m));
    s_version++;
}

const float* pmtlSunEyeToWorld()
{
    return s_eyeToWorld;
}


unsigned pmtlSunVersion()
{
    return s_version;
}

void pmtlSunParameters(float* direction, float* levels, float* soft, float* range)
{
    memcpy(range, s_range, sizeof(s_range));
    memcpy(direction, s_direction, sizeof(s_direction));
    memcpy(levels, s_levels, sizeof(s_levels));
    soft[0] = s_softDegrees > 0.0f ? tanf(s_softDegrees * 3.14159265f / 180.0f) : 0.0f;
    soft[1] = s_softDegrees > 0.0f ? s_rays : 1.0f;
    if(Mode() == 1)
        soft[1] = 4.0f;         // low: no rays; the map's taps (twice this, 8 at least)
    if(s_debug)
        soft[1] = -1.0f;        // the shader's debug view: one ray, the blocker's id as the colour
}

// scaled to luminance 1, then towards white by 1 - SHAR_SUN_TINT
static void Tint(const float* from, float* out)
{
    float l = 0.3f * from[0] + 0.59f * from[1] + 0.11f * from[2];
    for(int c = 0; c < 3; c++)
        out[c] = 1.0f + ((l > 0.0f ? from[c] / l : 1.0f) - 1.0f) * s_tint;
}

static void Mix(const float* a, const float* b, float t, float* out)
{
    for(int c = 0; c < 3; c++)
        out[c] = a[c] + (b[c] - a[c]) * t;
}

void pmtlSunColours(float* sun, float* shade)
{
    pmtlSunWanted();
    float elevation = asinf(s_direction[1] < -1.0f ? -1.0f : s_direction[1] > 1.0f ? 1.0f : s_direction[1]) *
                      180.0f / 3.14159265f;
    float t = (elevation - 5.0f) / 40.0f;      // 5 degrees up: the warmest, 45: the whitest
    t = t < 0.0f ? 0.0f : t > 1.0f ? 1.0f : t;
    t = t * t * (3.0f - 2.0f * t);
    bool night = s_level >= 0 && s_level < (int)(sizeof(kLevelNight) / sizeof(kLevelNight[0])) && kLevelNight[s_level];
    static const float kLowSun[3] = { 1.0f, 0.84f, 0.66f }, kHighSun[3] = { 1.0f, 0.97f, 0.92f };
    static const float kLowShade[3] = { 0.86f, 0.90f, 1.08f }, kHighShade[3] = { 0.93f, 0.96f, 1.04f };
    static const float kMoon[3] = { 0.86f, 0.93f, 1.08f }, kNightShade[3] = { 0.84f, 0.90f, 1.10f };
    float s[3], h[3];
    if(night)
    {
        memcpy(s, kMoon, sizeof(s));
        memcpy(h, kNightShade, sizeof(h));
    }
    else
    {
        Mix(kLowSun, kHighSun, t, s);
        Mix(kLowShade, kHighShade, t, h);
    }
    Tint(s_sunColourFixed ? s_fixedSunColour : s, sun);
    Tint(s_shadeColourFixed ? s_fixedShadeColour : h, shade);
}

void pmtlSunNoteLight(const float* eye, const float* colour)
{
    float strength = 0.3f * colour[0] + 0.59f * colour[1] + 0.11f * colour[2];
    if(strength <= s_bestLight)
        return;
    float w[3];
    for(int c = 0; c < 3; c++)
        w[c] = eye[0] * s_eyeToWorld[c] + eye[1] * s_eyeToWorld[4 + c] + eye[2] * s_eyeToWorld[8 + c];
    Normalise(w);
    if(w[1] < 0.05f)        // from below the horizon: a fill light
        return;
    s_bestLight = strength;
    memcpy(s_bestDirection, w, sizeof(w));
}

//-----------------------------------------------------------------------------
// Triangles
//-----------------------------------------------------------------------------

// the triangles of a draw as a list (strips unrolled, their winding kept, degenerate ones dropped); malloc'd
static unsigned* Triangles(const unsigned short* indices, unsigned count, bool strip, unsigned* triangles)
{
    unsigned n = strip ? (count >= 3 ? count - 2 : 0) : count / 3;
    unsigned* list = (unsigned*)malloc((n ? n : 1) * 3 * sizeof(unsigned));
    unsigned t = 0;
    for(unsigned i = 0; i < n; i++)
    {
        unsigned a, b, c;
        if(strip)
        {
            a = i;
            b = (i & 1) ? i + 2 : i + 1;
            c = (i & 1) ? i + 1 : i + 2;
        }
        else
        {
            a = i * 3;
            b = a + 1;
            c = a + 2;
        }
        if(indices)
        {
            a = indices[a];
            b = indices[b];
            c = indices[c];
        }
        if(a == b || b == c || a == c)
            continue;
        list[t * 3] = a;
        list[t * 3 + 1] = b;
        list[t * 3 + 2] = c;
        t++;
    }
    *triangles = t;
    return list;
}

void pmtlSunSmoothNormals(const float* p, unsigned vertexCount, const unsigned short* indices, unsigned count,
                         bool strip, float* normals)
{
    memset(normals, 0, vertexCount * 12);
    if(vertexCount == 0)
        return;
    // weld by position (1 mm): group[v] is the first vertex at v's position
    unsigned size = 1;
    while(size < vertexCount * 2)
        size <<= 1;
    int* table = (int*)malloc(size * sizeof(int));
    unsigned* group = (unsigned*)malloc(vertexCount * sizeof(unsigned));
    memset(table, 0xff, size * sizeof(int));
    for(unsigned v = 0; v < vertexCount; v++)
    {
        int q[3] = { (int)lrintf(p[v * 3] * 1000.0f), (int)lrintf(p[v * 3 + 1] * 1000.0f), (int)lrintf(p[v * 3 + 2] * 1000.0f) };
        unsigned h = ((unsigned)q[0] * 73856093u) ^ ((unsigned)q[1] * 19349663u) ^ ((unsigned)q[2] * 83492791u);
        group[v] = v;
        for(unsigned s = h & (size - 1);; s = (s + 1) & (size - 1))
        {
            if(table[s] < 0)
            {
                table[s] = (int)v;
                break;
            }
            unsigned o = (unsigned)table[s];
            if(lrintf(p[o * 3] * 1000.0f) == q[0] && lrintf(p[o * 3 + 1] * 1000.0f) == q[1] &&
               lrintf(p[o * 3 + 2] * 1000.0f) == q[2])
            {
                group[v] = o;
                break;
            }
        }
    }
    free(table);

    unsigned triangles;
    unsigned* list = Triangles(indices, count, strip, &triangles);
    // per triangle its area-weighted normal; per vertex the sum of its own triangles' (the side it faces)
    float* face = (float*)malloc((triangles ? triangles : 1) * 12);
    for(unsigned t = 0; t < triangles; t++)
    {
        unsigned a = list[t * 3], b = list[t * 3 + 1], c = list[t * 3 + 2];
        float* n = &face[t * 3];
        if(a >= vertexCount || b >= vertexCount || c >= vertexCount)
        {
            n[0] = n[1] = n[2] = 0.0f;
            continue;
        }
        float e1[3], e2[3];
        for(int k = 0; k < 3; k++)
        {
            e1[k] = p[b * 3 + k] - p[a * 3 + k];
            e2[k] = p[c * 3 + k] - p[a * 3 + k];
        }
        n[0] = e1[1] * e2[2] - e1[2] * e2[1];
        n[1] = e1[2] * e2[0] - e1[0] * e2[2];
        n[2] = e1[0] * e2[1] - e1[1] * e2[0];
        for(int i = 0; i < 3; i++)
            for(int k = 0; k < 3; k++)
                normals[list[t * 3 + i] * 3 + k] += n[k];
    }
    // the triangles at each position (counting sort by group)
    unsigned* start = (unsigned*)calloc(vertexCount + 1, sizeof(unsigned));
    unsigned* at = (unsigned*)malloc((triangles ? triangles : 1) * 3 * sizeof(unsigned));
    for(unsigned i = 0; i < triangles * 3; i++)
        if(list[i] < vertexCount)
            start[group[list[i]] + 1]++;
    for(unsigned v = 0; v < vertexCount; v++)
        start[v + 1] += start[v];
    unsigned* fill = (unsigned*)malloc(vertexCount * sizeof(unsigned));
    memcpy(fill, start, vertexCount * sizeof(unsigned));
    for(unsigned i = 0; i < triangles * 3; i++)
        if(list[i] < vertexCount)
            at[fill[group[list[i]]]++] = i / 3;
    free(fill);
    free(list);
    // a vertex takes the triangles at its position within ~37 degrees of its own (either winding: the game draws
    // with culling off): a wall's normal does not bend towards the walls round a corner (a darkened band along it)
    float* own = (float*)malloc(vertexCount * 12);
    memcpy(own, normals, vertexCount * 12);
    for(unsigned v = 0; v < vertexCount; v++)
    {
        float* ref = &own[v * 3];
        Normalise(ref);
        float sum[3] = { 0.0f, 0.0f, 0.0f };
        unsigned g = group[v];
        for(unsigned i = start[g]; i < start[g + 1]; i++)
        {
            const float* n = &face[at[i] * 3];
            float length = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if(length <= 0.0f)
                continue;
            float d = (n[0] * ref[0] + n[1] * ref[1] + n[2] * ref[2]) / length;
            if(fabsf(d) < 0.8f)
                continue;
            float sign = d < 0.0f ? -1.0f : 1.0f;
            for(int k = 0; k < 3; k++)
                sum[k] += n[k] * sign;
        }
        float* out = &normals[v * 3];
        if(sum[0] != 0.0f || sum[1] != 0.0f || sum[2] != 0.0f)
            memcpy(out, sum, 12);
        else
            memcpy(out, ref, 12);       // its own triangles span a crease: their mean (the shader takes the face's)
        Normalise(out);
    }
    free(own);
    free(at);
    free(start);
    free(face);
    free(group);
}

struct Blas
{
    pmtlAccelRef as;
    bool alpha;                 // alpha-tested: UVs and triangles in the geometry buffer
    float size;                 // bounding box diagonal
    float lo[3], hi[3];         // the bounding box
    // attached to the camera (sky pieces, a ring round it): its offset from the camera unchanged while it moves
    float offset[3], camera[3];
    unsigned offsetFrame;
    int attachedFrames;
    bool attached;
    unsigned geometry, geometryWords;
    unsigned long long address; // the structure's resource id, as the instances name it (0: none)
    unsigned version;
    int builds;
    bool live;
    bool huge;
    // low (Mode 1): no structure, the triangles for rasterising the map: positions, UVs when alpha-tested, uint32
    // triangles (shared memory)
    pmtlBuffer mesh;
    unsigned meshVertices, meshTriangles;
    int meshMask, meshCompare;  // the alpha test (meshMask >= 0: alpha-tested)
    float meshRef;
    struct Skin* skin;          // rebuilt every frame: updated instead (b.as is one of its structures)
    // a static caster's build input, kept (one retain): the world's merged structure is built from it again
    pmtlObjectRef input;        // id<MTLBuffer>: positions, then uint32 triangles
    unsigned inputVertices, inputTriangles;
};

// A caster rebuilt every frame (skinned characters; b.builds > 3): while its triangles stay the same, a new shape
// updates (refits) the last structure into the next instead of a build from scratch. pmtlFrames structures, inputs
// (positions, then the triangles) and scratches, used in turn: the one written was last read by a frame that is done
// (or by an earlier upload, which runs before this frame's).
struct Skin
{
    unsigned short* indices;    // as drawn: the same ones keep the structure
    unsigned count, vertexCount;
    bool strip;
    pmtlTexture* alphaTexture;
    int alphaCompare;
    float alphaRef;
    unsigned triangles;
    unsigned first, last;       // the vertices the triangles use (the bounds): first..last, or those in used
    unsigned* used;
    unsigned usedCount;
    pmtlBuffer input[pmtlFrames], scratch[pmtlFrames];
    pmtlAccelRef as[pmtlFrames];
    unsigned long long address[pmtlFrames];
    int current;                // b.as's
    unsigned long long serial;  // the frame it was last built or updated in
    unsigned updates;           // since the last full build
};

static const unsigned kSkinRebuild = 120;   // updates between full builds (a refitted tree loosens as the shape moves)
static const MTLAccelerationStructureUsage kSkinUsage = MTLAccelerationStructureUsageRefit |
                                                        MTLAccelerationStructureUsagePreferFastBuild;

static Blas* s_blas;
static unsigned s_blasCount, s_blasCapacity;
static unsigned* s_freeIds;
static unsigned s_freeCount, s_freeCapacity;
static pthread_mutex_t s_deadLock = PTHREAD_MUTEX_INITIALIZER;
static unsigned* s_dead;
static unsigned s_deadCount, s_deadCapacity;
static unsigned s_buildsThisFrame;

//-----------------------------------------------------------------------------
// Heaps: where the bottom levels live
//-----------------------------------------------------------------------------
// A top level names its bottom levels by resource id, which Metal cannot see: a pass that traces has to be told they
// are in use. Out of heaps that is one call for all of them (pmtlSunUse); the heaps are tracked, so a pass that
// traces waits for the builds before it.

static const size_t kHeapBytes = 32u * 1024 * 1024;
static const int kMaxHeaps = 256;
static pmtlObjectRef s_heaps[kMaxHeaps];        // id<MTLHeap>
static int s_heapCount;

// storage for a structure of that size (to be built); nil when there is no memory
static id<MTLAccelerationStructure> NewStructure(size_t size)
{
    id<MTLDevice> device = g_pmtl->Device();
    MTLSizeAndAlign need = [device heapAccelerationStructureSizeAndAlignWithSize:size];
    for(int i = s_heapCount - 1; i >= 0; i--)
    {
        id<MTLHeap> heap = s_heaps[i];
        if([heap maxAvailableSizeWithAlignment:need.align] < need.size)
            continue;
        id<MTLAccelerationStructure> as = [heap newAccelerationStructureWithSize:size];
        if(as)
            return as;
    }
    if(s_heapCount == kMaxHeaps)
        return nil;
    MTLHeapDescriptor* d = [MTLHeapDescriptor new];
    d.type = MTLHeapTypeAutomatic;
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeTracked;
    d.size = need.size + need.align > kHeapBytes ? need.size + need.align : kHeapBytes;
    id<MTLHeap> heap = [device newHeapWithDescriptor:d];
    if(!heap)
        return nil;
    s_heaps[s_heapCount++] = pmtlKeep(heap);
    return [heap newAccelerationStructureWithSize:size];
}

// heaps left empty (a level unloaded) go, but for one
static void TrimHeaps()
{
    int kept = 0;
    for(int i = 0; i < s_heapCount; i++)
    {
        id<MTLHeap> heap = s_heaps[i];
        if(kept > 0 && [heap usedSize] == 0)
            g_pmtl->RetireObject(heap);
        else
            s_heaps[kept++] = s_heaps[i];
    }
    s_heapCount = kept;
}

void pmtlSunUse(id<MTLRenderCommandEncoder> encoder)
{
    if(s_heapCount)
        [encoder useHeaps:(const id<MTLHeap>*)s_heaps count:s_heapCount stages:MTLRenderStageFragment];
}

//-----------------------------------------------------------------------------
// Builds: queued as the casters are drawn, encoded by pmtlSunEndFrame
//-----------------------------------------------------------------------------

struct Build
{
    void* descriptor;           // MTLAccelerationStructureDescriptor, one retain
    pmtlAccelRef destination;   // (alive until the frame is done: its owner's reference or Retire's)
    pmtlAccelRef source;        // a refit of this one; nil: a build
    pmtlBufferRef scratch;      // one retain
};

static Build* s_builds;
static unsigned s_buildCount, s_buildCapacity;

static void QueueBuild(MTLAccelerationStructureDescriptor* descriptor, id<MTLAccelerationStructure> destination,
                       id<MTLAccelerationStructure> source, id<MTLBuffer> scratch)
{
    if(s_buildCount == s_buildCapacity)
    {
        s_buildCapacity = s_buildCapacity * 2 + 256;
        s_builds = (Build*)realloc(s_builds, s_buildCapacity * sizeof(Build));
    }
    Build& b = s_builds[s_buildCount++];
    b.descriptor = (void*)CFBridgingRetain(descriptor);
    b.destination = destination;
    b.source = source;
    b.scratch = pmtlKeep(scratch);
}

// encoder: nil drops them (shutdown)
static void EncodeBuilds(id<MTLAccelerationStructureCommandEncoder> encoder)
{
    for(unsigned i = 0; i < s_buildCount; i++)
    {
        Build& b = s_builds[i];
        MTLAccelerationStructureDescriptor* descriptor = (MTLAccelerationStructureDescriptor*)CFBridgingRelease(b.descriptor);
        if(encoder && b.source)
            [encoder refitAccelerationStructure:b.source descriptor:descriptor destination:b.destination
                                  scratchBuffer:b.scratch scratchBufferOffset:0];
        else if(encoder)
            [encoder buildAccelerationStructure:b.destination descriptor:descriptor scratchBuffer:b.scratch
                            scratchBufferOffset:0];
        pmtlDrop(b.scratch);
    }
    s_buildCount = 0;
}

static void GeometryFree(unsigned offset, unsigned words);

static void FreeSkin(Blas& b, bool now)
{
    Skin* s = b.skin;
    if(!s)
        return;
    for(int f = 0; f < pmtlFrames; f++)
    {
        if(now)
        {
            pmtlDrop(s->as[f]);
            g_pmtl->DestroyNow(s->input[f]);
            g_pmtl->DestroyNow(s->scratch[f]);
        }
        else
        {
            g_pmtl->RetireObject(s->as[f]);
            g_pmtl->Retire(s->input[f]);
            g_pmtl->Retire(s->scratch[f]);
        }
    }
    free(s->indices);
    free(s->used);
    free(s);
    b.skin = NULL;
    b.as = nil;
}

static void ReleaseBlas(Blas& b)
{
    if(b.skin)
        FreeSkin(b, false);
    g_pmtl->RetireObject(b.as);
    g_pmtl->RetireObject(b.input);
    b.input = nil;
    g_pmtl->Retire(b.mesh);
    if(b.alpha)
        GeometryFree(b.geometry, b.geometryWords);
    b.alpha = false;
    b.as = nil;
    b.address = 0;
}

static unsigned long long StructureId(id<MTLAccelerationStructure> as)
{
    return [as gpuResourceID]._impl;
}

//-----------------------------------------------------------------------------
// Alpha-tested casters: the table (a uvec4 per id: UV and triangle offsets in the geometry, mask | compare << 16,
// alpha ref), the masks (64x64 alpha bytes per texture) and the geometry (first fit; a range freed while a frame in
// flight reads it can only misplace a shadow for that frame)
//-----------------------------------------------------------------------------

static pmtlBuffer s_casterTable, s_masks, s_geometry;
static pmtlBuffer s_mapBuffer;      // the baked map (s_bake), heights as floats: level, row, column
struct Range { unsigned offset, words; };
static Range* s_geometryFree;
static unsigned s_geometryFreeCount, s_geometryFreeCapacity;

static bool GeometryAlloc(unsigned words, unsigned* offset)
{
    for(unsigned i = 0; i < s_geometryFreeCount; i++)
    {
        Range& r = s_geometryFree[i];
        if(r.words < words)
            continue;
        *offset = r.offset;
        r.offset += words;
        r.words -= words;
        if(r.words == 0)
        {
            memmove(&s_geometryFree[i], &s_geometryFree[i + 1], (s_geometryFreeCount - i - 1) * sizeof(Range));
            s_geometryFreeCount--;
        }
        return true;
    }
    return false;
}

static void GeometryFree(unsigned offset, unsigned words)
{
    // in offset order, merged with the neighbours it touches
    unsigned i = 0;
    while(i < s_geometryFreeCount && s_geometryFree[i].offset < offset)
        i++;
    bool before = i > 0 && s_geometryFree[i - 1].offset + s_geometryFree[i - 1].words == offset;
    bool after = i < s_geometryFreeCount && offset + words == s_geometryFree[i].offset;
    if(before && after)
    {
        s_geometryFree[i - 1].words += words + s_geometryFree[i].words;
        memmove(&s_geometryFree[i], &s_geometryFree[i + 1], (s_geometryFreeCount - i - 1) * sizeof(Range));
        s_geometryFreeCount--;
    }
    else if(before)
        s_geometryFree[i - 1].words += words;
    else if(after)
    {
        s_geometryFree[i].offset = offset;
        s_geometryFree[i].words += words;
    }
    else
    {
        if(s_geometryFreeCount == s_geometryFreeCapacity)
        {
            s_geometryFreeCapacity = s_geometryFreeCapacity * 2 + 64;
            s_geometryFree = (Range*)realloc(s_geometryFree, s_geometryFreeCapacity * sizeof(Range));
        }
        memmove(&s_geometryFree[i + 1], &s_geometryFree[i], (s_geometryFreeCount - i) * sizeof(Range));
        s_geometryFree[i].offset = offset;
        s_geometryFree[i].words = words;
        s_geometryFreeCount++;
    }
}
static pthread_mutex_t s_maskLock = PTHREAD_MUTEX_INITIALIZER;
static pmtlTexture* s_maskOwner[kMaxMasks];

static int MaskSlot(pmtlTexture* texture)
{
    if(!s_masks.mapped)
        return -1;
    pthread_mutex_lock(&s_maskLock);
    int slot = -1, empty = -1;
    for(int i = 0; i < kMaxMasks && slot < 0; i++)
    {
        if(s_maskOwner[i] == texture)
            slot = i;
        else if(!s_maskOwner[i] && empty < 0)
            empty = i;
    }
    if(slot < 0 && empty >= 0 &&
       texture->AlphaMask(s_masks.mapped + (size_t)empty * kMaskSize * kMaskSize, kMaskSize))
    {
        s_maskOwner[empty] = texture;
        slot = empty;
    }
    pthread_mutex_unlock(&s_maskLock);
    return slot;
}

void pmtlSunForgetTexture(pmtlTexture* texture)
{
    pthread_mutex_lock(&s_maskLock);
    for(int i = 0; i < kMaxMasks; i++)
        if(s_maskOwner[i] == texture)
            s_maskOwner[i] = NULL;
    pthread_mutex_unlock(&s_maskLock);
}

bool pmtlSunBuffers(pmtlBufferRef* buffers)
{
    if(!s_casterTable.buffer || !s_masks.buffer || !s_geometry.buffer || !s_mapBuffer.buffer)
        return false;
    buffers[0] = s_casterTable.buffer;
    buffers[1] = s_masks.buffer;
    buffers[2] = s_geometry.buffer;
    buffers[3] = s_mapBuffer.buffer;
    return true;
}

static void SetBounds(Blas& b, const float* lo, const float* hi)
{
    float d[3] = { hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2] };
    b.size = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    memcpy(b.lo, lo, 12);
    memcpy(b.hi, hi, 12);
    b.huge = b.size > kHugeSize;
}

// the bounds of the triangles in list into b
static void CasterBounds(Blas& b, const float* positions, const unsigned* list, unsigned triangles)
{
    float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f };
    for(unsigned t = 0; t < triangles * 3; t++)
        for(int k = 0; k < 3; k++)
        {
            float v = positions[list[t] * 3 + k];
            lo[k] = v < lo[k] ? v : lo[k];
            hi[k] = v > hi[k] ? v : hi[k];
        }
    SetBounds(b, lo, hi);
}

// a caster's triangles as a list (those in range; NULL: none), its bounds into b; malloc'd
static unsigned* CasterTriangles(Blas& b, const float* positions, unsigned vertexCount, const unsigned short* indices,
                                 unsigned count, bool strip, unsigned* triangles)
{
    unsigned* list = Triangles(indices, count, strip, triangles);
    unsigned kept = 0;
    for(unsigned t = 0; t < *triangles; t++)
    {
        unsigned* tri = &list[t * 3];
        if(tri[0] >= vertexCount || tri[1] >= vertexCount || tri[2] >= vertexCount)
            continue;
        memmove(&list[kept * 3], tri, 12);
        kept++;
    }
    *triangles = kept;
    if(kept == 0)
    {
        free(list);
        return NULL;
    }
    CasterBounds(b, positions, list, kept);
    return list;
}

// low: the triangles kept for rasterising the map (alphaSlot >= 0: alpha-tested, with the UVs)
static bool BuildMesh(Blas& b, const float* positions, const float* uvs, unsigned vertexCount,
                      const unsigned short* indices, unsigned count, bool strip, int alphaSlot, int alphaCompare,
                      float alphaRef)
{
    bool alpha = alphaSlot >= 0 && uvs;
    unsigned triangles;
    unsigned* list = CasterTriangles(b, positions, vertexCount, indices, count, strip, &triangles);
    if(!list)
        return false;
    size_t vertexBytes = (size_t)vertexCount * 12, uvBytes = alpha ? (size_t)vertexCount * 8 : 0;
    if(!g_pmtl->CreateBuffer(vertexBytes + uvBytes + (size_t)triangles * 12, true, &b.mesh))
    {
        free(list);
        return false;
    }
    memcpy(b.mesh.mapped, positions, vertexBytes);
    if(alpha)
        memcpy(b.mesh.mapped + vertexBytes, uvs, uvBytes);
    memcpy(b.mesh.mapped + vertexBytes + uvBytes, list, (size_t)triangles * 12);
    free(list);
    b.meshVertices = vertexCount;
    b.meshTriangles = triangles;
    b.meshMask = alpha ? alphaSlot : -1;
    b.meshCompare = alphaCompare;
    b.meshRef = alphaRef;
    s_buildsThisFrame++;
    return true;
}

// what a build reads of a caster: positions, then uint32 triangles, in input (alpha-tested: the shaders decide)
static MTLPrimitiveAccelerationStructureDescriptor* BlasDescriptor(id<MTLBuffer> input, unsigned vertexCount,
                                                                   unsigned triangles, bool alpha,
                                                                   MTLAccelerationStructureUsage usage)
{
    MTLAccelerationStructureTriangleGeometryDescriptor* geometry = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geometry.vertexBuffer = input;
    geometry.vertexStride = 12;
    geometry.vertexFormat = MTLAttributeFormatFloat3;
    geometry.indexBuffer = input;
    geometry.indexBufferOffset = (size_t)vertexCount * 12;
    geometry.indexType = MTLIndexTypeUInt32;
    geometry.triangleCount = triangles;
    geometry.opaque = !alpha;
    MTLPrimitiveAccelerationStructureDescriptor* d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[ geometry ];
    d.usage = usage;
    return d;
}

// the skin's next structure from positions: an update of the current one, or every kSkinRebuild a full build
static void SkinBuild(Blas& b, const float* positions, bool update)
{
    Skin* s = b.skin;
    int next = (s->current + 1) % pmtlFrames;
    memcpy(s->input[next].mapped, positions, (size_t)s->vertexCount * 12);
    MTLPrimitiveAccelerationStructureDescriptor* d = BlasDescriptor(s->input[next].buffer, s->vertexCount, s->triangles,
                                                                    b.alpha, kSkinUsage);
    bool refit = update && s->updates < kSkinRebuild;
    s->updates = refit ? s->updates + 1 : 0;
    QueueBuild(d, s->as[next], refit ? s->as[s->current] : nil, s->scratch[next].buffer);
    s->current = next;
    s->serial = g_pmtl->FrameSerial();
    b.as = s->as[next];
    b.address = s->address[next];
    s_buildsThisFrame++;
}

// b rebuilt every frame: its skin, built from positions (list freed)
static bool MakeSkin(Blas& b, const float* positions, unsigned vertexCount, unsigned* list, unsigned triangles,
                     const unsigned short* indices, unsigned count, bool strip, pmtlTexture* alphaTexture,
                     int alphaCompare, float alphaRef)
{
    Skin* s = (Skin*)calloc(1, sizeof(Skin));
    b.skin = s;
    s->indices = (unsigned short*)malloc((size_t)count * 2);
    memcpy(s->indices, indices, (size_t)count * 2);
    s->count = count;
    s->vertexCount = vertexCount;
    s->strip = strip;
    s->alphaTexture = alphaTexture;
    s->alphaCompare = alphaCompare;
    s->alphaRef = alphaRef;
    s->triangles = triangles;
    // the vertices used, for the bounds: usually a run with none left out
    unsigned char* seen = (unsigned char*)calloc(vertexCount, 1);
    s->first = vertexCount;
    s->last = 0;
    for(unsigned t = 0; t < triangles * 3; t++)
    {
        unsigned v = list[t];
        seen[v] = 1;
        s->first = v < s->first ? v : s->first;
        s->last = v > s->last ? v : s->last;
    }
    unsigned n = 0;
    for(unsigned v = s->first; v <= s->last; v++)
        n += seen[v];
    if(n != s->last - s->first + 1)
    {
        s->used = (unsigned*)malloc(n * sizeof(unsigned));
        for(unsigned v = s->first; v <= s->last; v++)
            if(seen[v])
                s->used[s->usedCount++] = v;
    }
    free(seen);

    size_t vertexBytes = (size_t)vertexCount * 12;
    MTLAccelerationStructureSizes sizes;
    memset(&sizes, 0, sizeof(sizes));
    for(int f = 0; f < pmtlFrames; f++)
    {
        bool ok = g_pmtl->CreateBuffer(vertexBytes + (size_t)triangles * 12, true, &s->input[f]);
        if(ok && f == 0)
            sizes = [g_pmtl->Device() accelerationStructureSizesWithDescriptor:
                     BlasDescriptor(s->input[0].buffer, vertexCount, triangles, b.alpha, kSkinUsage)];
        size_t scratch = sizes.buildScratchBufferSize > sizes.refitScratchBufferSize ? sizes.buildScratchBufferSize :
                                                                                       sizes.refitScratchBufferSize;
        ok = ok && g_pmtl->CreateBuffer(scratch, false, &s->scratch[f]);
        id<MTLAccelerationStructure> as = ok ? NewStructure(sizes.accelerationStructureSize) : nil;
        if(!as)
        {
            free(list);
            FreeSkin(b, false);
            return false;
        }
        s->as[f] = pmtlKeep(as);
        s->address[f] = StructureId(as);
        memcpy(s->input[f].mapped + vertexBytes, list, (size_t)triangles * 12);
    }
    free(list);
    SkinBuild(b, positions, false);
    return true;
}

static void SkinBounds(Blas& b, const float* positions)
{
    const Skin* s = b.skin;
    float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f };
    unsigned n = s->used ? s->usedCount : s->last - s->first + 1;
    for(unsigned i = 0; i < n; i++)
    {
        const float* p = &positions[(s->used ? s->used[i] : s->first + i) * 3];
        for(int k = 0; k < 3; k++)
        {
            lo[k] = p[k] < lo[k] ? p[k] : lo[k];
            hi[k] = p[k] > hi[k] ? p[k] : hi[k];
        }
    }
    SetBounds(b, lo, hi);
}

// a new shape for a skinned caster with the same triangles: its structure updated (false: build it again)
static bool UpdateSkin(Blas& b, const float* positions, unsigned vertexCount, const unsigned short* indices,
                       unsigned count, bool strip, pmtlTexture* alphaTexture, int alphaCompare, float alphaRef)
{
    Skin* s = b.skin;
    if(!s || !b.live || s->vertexCount != vertexCount || s->count != count || s->strip != strip ||
       s->alphaTexture != alphaTexture || s->alphaCompare != alphaCompare || s->alphaRef != alphaRef ||
       memcmp(s->indices, indices, (size_t)count * 2) != 0)
        return false;
    SkinBounds(b, positions);
    if(s->serial == g_pmtl->FrameSerial())
        // a second shape this frame: the build queued for the first reads it when the frame is submitted
        memcpy(s->input[s->current].mapped, positions, (size_t)vertexCount * 12);
    else
        SkinBuild(b, positions, true);
    return true;
}

// alphaSlot >= 0: alpha-tested (uvs, the mask and the test written to the table at caster). Rebuilt often (builds > 3):
// made as a skin (alphaTexture and the test kept to tell when it changes)
static bool BuildBlas(Blas& b, unsigned caster, const float* positions, const float* uvs, unsigned vertexCount,
                      const unsigned short* indices, unsigned count, bool strip, int alphaSlot, pmtlTexture* alphaTexture,
                      int alphaCompare, float alphaRef)
{
    bool alpha = alphaSlot >= 0 && uvs && caster < kMaxCasterIds && s_casterTable.mapped;
    b.alpha = false;
    unsigned triangles;
    unsigned* list = CasterTriangles(b, positions, vertexCount, indices, count, strip, &triangles);
    if(!list)
        return false;

    size_t vertexBytes = (size_t)vertexCount * 12;
    size_t triangleBytes = (size_t)triangles * 12;
    unsigned offset = 0, words = vertexCount * 2 + triangles * 3;
    if(alpha && GeometryAlloc(words, &offset))
    {
        unsigned* g = (unsigned*)s_geometry.mapped + offset;
        memcpy(g, uvs, (size_t)vertexCount * 8);
        memcpy(g + vertexCount * 2, list, triangleBytes);
        unsigned* row = (unsigned*)s_casterTable.mapped + caster * 4;
        row[0] = offset;
        row[1] = offset + vertexCount * 2;
        row[2] = (unsigned)alphaSlot | ((unsigned)alphaCompare << 16);
        memcpy(&row[3], &alphaRef, 4);
        b.geometry = offset;
        b.geometryWords = words;
        b.alpha = true;         // freed with the structure from here on
    }
    else if(alpha)
    {
        // no room: it would cast as solid cards
        free(list);
        return false;
    }
    if(b.builds > 3)
        return MakeSkin(b, positions, vertexCount, list, triangles, indices, count, strip, alphaTexture, alphaCompare,
                        alphaRef);

    // the input in shared memory, read by the build straight from there (the queued build keeps it)
    id<MTLDevice> device = g_pmtl->Device();
    id<MTLBuffer> input = [device newBufferWithLength:vertexBytes + triangleBytes options:MTLResourceStorageModeShared];
    if(!input)
    {
        free(list);
        return false;
    }
    unsigned char* mapped = (unsigned char*)[input contents];
    memcpy(mapped, positions, vertexBytes);
    memcpy(mapped + vertexBytes, list, triangleBytes);
    free(list);

    MTLPrimitiveAccelerationStructureDescriptor* d = BlasDescriptor(input, vertexCount, triangles, alpha,
                                                                    MTLAccelerationStructureUsageNone);
    MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:d];
    id<MTLBuffer> scratch = [device newBufferWithLength:sizes.buildScratchBufferSize ? sizes.buildScratchBufferSize : 16
                                                options:MTLResourceStorageModePrivate];
    id<MTLAccelerationStructure> as = scratch ? NewStructure(sizes.accelerationStructureSize) : nil;
    if(!as)
        return false;
    b.as = pmtlKeep(as);
    b.address = StructureId(as);
    b.alpha = alpha;
    g_pmtl->RetireObject(b.input);
    b.input = pmtlKeep(input);
    b.inputVertices = vertexCount;
    b.inputTriangles = triangles;
    QueueBuild(d, as, nil, scratch);
    s_buildsThisFrame++;
    return true;
}

void pmtlSunDrawing(const char* material, const char* file)
{
    s_drawingMaterial = material;
    s_drawingFile = file;
}

void pmtlSunForget(unsigned id)
{
    if(!id)
        return;
    pthread_mutex_lock(&s_deadLock);
    if(s_deadCount == s_deadCapacity)
    {
        s_deadCapacity = s_deadCapacity * 2 + 64;
        s_dead = (unsigned*)realloc(s_dead, s_deadCapacity * sizeof(unsigned));
    }
    s_dead[s_deadCount++] = id;
    pthread_mutex_unlock(&s_deadLock);
}

static unsigned NewId()
{
    if(s_freeCount)
        return s_freeIds[--s_freeCount];
    if(s_blasCount + 1 >= s_blasCapacity)
    {
        s_blasCapacity = s_blasCapacity * 2 + 1024;
        s_blas = (Blas*)realloc(s_blas, s_blasCapacity * sizeof(Blas));
    }
    unsigned id = ++s_blasCount;    // 0 is "none"
    memset(&s_blas[id], 0, sizeof(Blas));
    return id;
}

//-----------------------------------------------------------------------------
// Instances: this frame's draws and the static ones seen lately
//-----------------------------------------------------------------------------

struct Instance
{
    unsigned id;
    int key[12];                // the transform quantised (rotation 1/1024, translation 1/64 m)
    float transform[12];        // object -> world, 3 rows of 4
    unsigned lastFrame;
    unsigned streak;            // frames running seen with this transform
    unsigned lastMs;
    bool keep;                  // pre-lit world: may stay out of view, in lit draws' rays (mask)
    // baked (s_bake): pre-lit, the same transform 3 frames running and not rebuilt often: in the world's scene, not
    // the draws' once its footprint is baked (ticket)
    bool world;
    unsigned ticket;
    int builds;                 // its structure's builds when it became world: rebuilt since, its footprint again
    unsigned missing;           // frames running in view, near and not drawn
    unsigned merged;            // the merged world structure it is in (Merged::generation; 0: none)
    float centre[3], radius;    // world space bounding sphere
};

static Instance* s_instances;
static unsigned s_instanceCount, s_instanceCapacity;
static int* s_hash;
static unsigned s_hashSize;
static unsigned s_frame = 1;
static unsigned s_worldEyeFrame;

const float* pmtlSunWorldEye()
{
    return s_worldEye;
}

bool pmtlSunWorldCamera()
{
    return s_worldEyeFrame == s_frame && memcmp(s_eyeToWorld, s_worldEye, sizeof(s_worldEye)) == 0;
}

static unsigned HashInstance(unsigned id, const int* key)
{
    unsigned h = id * 2654435761u;
    for(int i = 0; i < 12; i++)
        h = (h ^ (unsigned)key[i]) * 16777619u;
    return h;
}

static void RebuildHash()
{
    unsigned want = 1024;
    while(want < s_instanceCount * 2 + 64)
        want <<= 1;
    if(want != s_hashSize)
    {
        free(s_hash);
        s_hash = (int*)malloc(want * sizeof(int));
        s_hashSize = want;
    }
    memset(s_hash, 0xff, s_hashSize * sizeof(int));
    for(unsigned i = 0; i < s_instanceCount; i++)
    {
        unsigned s = HashInstance(s_instances[i].id, s_instances[i].key) & (s_hashSize - 1);
        while(s_hash[s] >= 0)
            s = (s + 1) & (s_hashSize - 1);
        s_hash[s] = (int)i;
    }
}

void pmtlSunAddCaster(unsigned* id, unsigned version, const float* positions, const float* uvs, unsigned vertexCount,
                     const unsigned short* indices, unsigned count, bool strip, const float* mv, bool keep,
                     pmtlTexture* alphaTexture, int alphaCompare, float alphaRef)
{
    int mode = Mode();
    // low: only the static world casts (into the map); lit things (cars, characters) keep their blob shadows
    if(mode == 0 || vertexCount == 0 || (mode == 1 && !keep) || mode != s_casterMode)
        return;
    if(!*id)
        *id = NewId();
    Blas& b = s_blas[*id];
    if(!b.live || b.version != version)
    {
        // rebuilt every frame (skinned characters, animated things): a budget per frame, the old shape meanwhile
        if(s_buildsThisFrame >= kMaxBuildsPerFrame && b.builds > 3)
        {
            if(!b.as && !b.mesh.buffer)
                return;
        }
        else if(UpdateSkin(b, positions, vertexCount, indices, count, strip, alphaTexture, alphaCompare, alphaRef))
        {
            b.version = version;
            b.builds++;
        }
        else
        {
            ReleaseBlas(b);
            b.live = true;
            b.version = version;
            b.builds++;
            int slot = alphaTexture ? MaskSlot(alphaTexture) : -1;
            if(alphaTexture && slot < 0)
                return;         // no mask: it would cast as a solid card
            if(mode == 1 ? !BuildMesh(b, positions, uvs, vertexCount, indices, count, strip, slot, alphaCompare, alphaRef) :
                           !BuildBlas(b, *id, positions, uvs, vertexCount, indices, count, strip, slot, alphaTexture,
                                      alphaCompare, alphaRef))
                return;
            if(s_logLevel >= 2 && b.builds == 1)
                fprintf(stderr, "PDDI sun: caster %u = %s (%s), %.1f m, %u vertices, %u indices, %s\n", *id,
                        s_drawingMaterial, s_drawingFile, b.size, vertexCount, count, keep ? "world" : "lit");
        }
    }
    if((!b.as && !b.mesh.buffer) || b.huge)
        return;

    // object -> world = model-view (GL eye) * eye -> world, row vectors; the instance's matrix is its transpose
    const float* e = s_eyeToWorld;
    float w[16];
    for(int r = 0; r < 4; r++)
        for(int c = 0; c < 4; c++)
            w[r * 4 + c] = mv[r * 4] * e[c] + mv[r * 4 + 1] * e[4 + c] + mv[r * 4 + 2] * e[8 + c] + mv[r * 4 + 3] * e[12 + c];
    // drawn at the camera, or kept at the same offset from it while it moves (a 19 m ring round it cast a ring
    // shadow that followed the player): not scenery. Only big things: a closely followed player is not caught.
    float offset[3] = { w[12] - e[12], w[13] - e[13], w[14] - e[14] };
    if(offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2] < 0.25f)
        return;
    if(b.size > 8.0f && b.offsetFrame != s_frame)
    {
        float moved = fabsf(e[12] - b.camera[0]) + fabsf(e[13] - b.camera[1]) + fabsf(e[14] - b.camera[2]);
        float drift = fabsf(offset[0] - b.offset[0]) + fabsf(offset[1] - b.offset[1]) + fabsf(offset[2] - b.offset[2]);
        if(b.offsetFrame + 1 == s_frame && moved > 0.02f)
        {
            b.attachedFrames = drift < 0.002f ? b.attachedFrames + 1 : 0;
            if(b.attachedFrames >= 3 && !b.attached)
            {
                b.attached = true;
                if(s_log)
                    fprintf(stderr, "PDDI sun: caster %u (%.1f m) moves with the camera: not casting\n", *id, b.size);
            }
        }
        memcpy(b.offset, offset, sizeof(offset));
        b.camera[0] = e[12];
        b.camera[1] = e[13];
        b.camera[2] = e[14];
        b.offsetFrame = s_frame;
    }
    if(b.attached)
        return;
    // the frame's first: the world is drawn before the HUD (the radar's map, 150 m up, casts at the power plant)
    if(s_worldEyeFrame != s_frame)
    {
        memcpy(s_worldEye, s_eyeToWorld, sizeof(s_worldEye));
        memcpy(s_worldProjection, s_viewProjection, sizeof(s_worldProjection));
        s_worldEyeFrame = s_frame;
    }
    Instance in;
    memset(&in, 0, sizeof(in));
    in.id = *id;
    in.keep = keep;
    for(int row = 0; row < 3; row++)
    {
        for(int col = 0; col < 3; col++)
            in.transform[row * 4 + col] = w[col * 4 + row];
        in.transform[row * 4 + 3] = w[12 + row];
    }
    for(int i = 0; i < 12; i++)
        in.key[i] = (int)lrintf(in.transform[i] * ((i & 3) == 3 ? 64.0f : 1024.0f));
    float c[3] = { (b.lo[0] + b.hi[0]) * 0.5f, (b.lo[1] + b.hi[1]) * 0.5f, (b.lo[2] + b.hi[2]) * 0.5f };
    float scale = 0.0f;
    for(int row = 0; row < 3; row++)
    {
        in.centre[row] = in.transform[row * 4] * c[0] + in.transform[row * 4 + 1] * c[1] +
                         in.transform[row * 4 + 2] * c[2] + in.transform[row * 4 + 3];
        float column = sqrtf(in.transform[row] * in.transform[row] + in.transform[4 + row] * in.transform[4 + row] +
                             in.transform[8 + row] * in.transform[8 + row]);
        scale = column > scale ? column : scale;
    }
    in.radius = b.size * 0.5f * scale;

    if(s_hashSize == 0)
        RebuildHash();
    unsigned s = HashInstance(in.id, in.key) & (s_hashSize - 1);
    for(; s_hash[s] >= 0; s = (s + 1) & (s_hashSize - 1))
    {
        Instance& o = s_instances[s_hash[s]];
        if(o.id == in.id && memcmp(o.key, in.key, sizeof(in.key)) == 0)
        {
            if(o.lastFrame != s_frame)
                o.streak = o.lastFrame + 1 == s_frame ? o.streak + 1 : 1;
            o.lastFrame = s_frame;
            o.lastMs = SDL_GetTicks();
            o.keep = keep;
            o.missing = 0;
            return;
        }
    }
    if(s_instanceCount * 2 + 64 > s_hashSize)
    {
        // the table is full enough: append and rebuild
        if(s_instanceCount == s_instanceCapacity)
        {
            s_instanceCapacity = s_instanceCapacity * 2 + 1024;
            s_instances = (Instance*)realloc(s_instances, s_instanceCapacity * sizeof(Instance));
        }
        in.lastFrame = s_frame;
        in.streak = 1;
        in.lastMs = SDL_GetTicks();
        s_instances[s_instanceCount++] = in;
        RebuildHash();
        return;
    }
    if(s_instanceCount == s_instanceCapacity)
    {
        s_instanceCapacity = s_instanceCapacity * 2 + 1024;
        s_instances = (Instance*)realloc(s_instances, s_instanceCapacity * sizeof(Instance));
    }
    in.lastFrame = s_frame;
    in.streak = 1;
    in.lastMs = SDL_GetTicks();
    s_hash[s] = (int)s_instanceCount;
    s_instances[s_instanceCount++] = in;
}

//-----------------------------------------------------------------------------
// Top level: one per frame in flight, rebuilt every frame
//-----------------------------------------------------------------------------

// the draws' (this frame's casters; baked: only what the map does not hold yet) and the world's (what the map is baked
// from; the draws trace it where the map cannot draw an edge)
struct Tlas
{
    pmtlAccelRef as;
    pmtlBuffer scratch, instances, count;   // count: the instances to build from, a uint32
    void* descriptor;                       // MTLIndirectInstanceAccelerationStructureDescriptor, one retain
    unsigned built;                         // the instances it was last built from + 1 (0: never built)
};

struct Scene
{
    Tlas draws, world;
};

typedef MTLIndirectAccelerationStructureInstanceDescriptor SunInstance;

static Scene s_scenes[pmtlFrames];
static bool s_scenesMade = false;

static bool MakeTlas(Tlas& t)
{
    if(!g_pmtl->CreateBuffer((size_t)kMaxInstances * sizeof(SunInstance), true, &t.instances) ||
       !g_pmtl->CreateBuffer(16, true, &t.count))
        return false;
    MTLIndirectInstanceAccelerationStructureDescriptor* d = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
    d.instanceDescriptorBuffer = t.instances.buffer;
    d.instanceDescriptorStride = sizeof(SunInstance);
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    d.maxInstanceCount = kMaxInstances;
    d.instanceCountBuffer = t.count.buffer;
    d.usage = MTLAccelerationStructureUsagePreferFastBuild;
    MTLAccelerationStructureSizes sizes = [g_pmtl->Device() accelerationStructureSizesWithDescriptor:d];
    id<MTLAccelerationStructure> as = [g_pmtl->Device() newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    if(!as || !g_pmtl->CreateBuffer(sizes.buildScratchBufferSize, false, &t.scratch))
        return false;
    t.as = pmtlKeep(as);
    t.descriptor = (void*)CFBridgingRetain(d);
    return true;
}

static void DestroyTlas(Tlas& t)
{
    pmtlDrop(t.as);
    if(t.descriptor)
        CFRelease((CFTypeRef)t.descriptor);
    g_pmtl->DestroyNow(t.scratch);
    g_pmtl->DestroyNow(t.instances);
    g_pmtl->DestroyNow(t.count);
    memset(&t, 0, sizeof(t));
}

// the buffers the programs read (bindings 6-9), and with ray queries the scenes
static bool MakeScenes()
{
    if(!g_pmtl->CreateBuffer((size_t)kMaxCasterIds * 16, true, &s_casterTable) ||
       !g_pmtl->CreateBuffer((size_t)kMaxMasks * kMaskSize * kMaskSize, true, &s_masks) ||
       !g_pmtl->CreateBuffer((size_t)kGeometryWords * 4, true, &s_geometry) ||
       !g_pmtl->CreateBuffer(kMapBytes + (size_t)kSkyCount * 8, false, &s_mapBuffer))
        return false;
    s_geometryFreeCount = 0;
    GeometryFree(0, kGeometryWords);
    if(!g_pmtl->rayQuery)
        return true;
    for(int f = 0; f < pmtlFrames; f++)
        if(!MakeTlas(s_scenes[f].draws) || (s_bake && !MakeTlas(s_scenes[f].world)))
            return false;
    return true;
}

bool pmtlSunPrepare()
{
    if(!pmtlSunReady() || s_scenesFailed)
        return false;
    if(!s_scenesMade)
    {
        s_scenesMade = true;
        bool made;
        @autoreleasepool
        {
            made = MakeScenes();
        }
        if(!made)
        {
            // (before the programs are built: they are made without the sun's code, pmtlSunReady)
            fprintf(stderr, "PDDI: cannot make the sun's scene\n");
            s_scenesFailed = true;
            return false;
        }
    }
    return true;
}

// the draws' scene
id<MTLAccelerationStructure> pmtlSunScene()
{
    if(!pmtlSunPrepare() || !g_pmtl->rayQuery)
        return nil;
    return s_scenes[g_pmtl->FrameSerial() % pmtlFrames].draws.as;
}

id<MTLAccelerationStructure> pmtlSunWorldScene()
{
    id<MTLAccelerationStructure> draws = pmtlSunScene();
    const Tlas& world = s_scenes[g_pmtl->FrameSerial() % pmtlFrames].world;
    return draws && world.as ? world.as : draws;
}

// out is in the shared instance buffer: filled here, then written in one copy
static void FillInstance(SunInstance& out, const Instance& in)
{
    SunInstance local;
    // Metal's matrix is 4 columns of 3, the instance's 3 rows of 4
    for(int c = 0; c < 4; c++)
        for(int r = 0; r < 3; r++)
            local.transformationMatrix.columns[c].elements[r] = in.transform[r * 4 + c];
    const Blas& b = s_blas[in.id];
    local.options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling |
                    (b.alpha ? MTLAccelerationStructureInstanceOptionNonOpaque : MTLAccelerationStructureInstanceOptionOpaque);
    local.mask = in.keep ? 0x01 : 0x02;     // the world; lit things (cars), which lit draws' rays skip
    local.intersectionFunctionTableOffset = 0;
    local.userID = in.id;                   // the caster table's row (alpha-tested), SHAR_SUN_DEBUG's colour
    local.accelerationStructureID._impl = b.address;
    memcpy(&out, &local, sizeof(local));
}

//-----------------------------------------------------------------------------
// The baked map (s_bake): the world's shadow as the sun sees it
//-----------------------------------------------------------------------------
// kMapLevels levels of kMapSize x kMapSize texels on the plane facing the sun (u along s_basis[0], v along
// s_basis[1], the shaders' disc axes), each level's texel twice the last's, centred on the camera and moved in steps.
// Toroidal: texel (x, y) is stored at (x & (kMapSize - 1), y & (kMapSize - 1)), so a move bakes only the strips that
// came in. A texel holds the height towards the sun (dot(p, sun)) of the first surface its ray from the sun meets in
// the world's scene (static pre-lit instances, -1e30: none); draws compare their own height with it (glshaders.cpp).
// Baked in the upload command buffer, a budget of texels a frame: first the strips (until a level's are done its
// valid window is what was baked before), then the tiles (kMapTile texels square) under the footprints of casters
// that came, went or changed. Each mark has a ticket; a caster drawn this frame stays in the draws' scene until no
// tile marked by then is left.

struct MapRect
{
    int x0, y0, x1, y1;         // texel indices, x1 and y1 past the end
};

static const int kMapTile = 64;
static const int kMapTiles = kMapSize / kMapTile;   // across a level

struct MapLevel
{
    MapRect window, valid;
    MapRect strips[4];
    int stripCount;
    bool placed;
    // tiles to bake again, toroidal as the texels: the tile (x, y) a slot was marked for
    int tile[kMapTiles * kMapTiles][2];
    bool dirty[kMapTiles * kMapTiles];
};

static MapLevel s_map[kMapLevels];
static float s_basis[2][3];
static unsigned s_dirtyTiles;
static unsigned s_ticket, s_bakedTicket;
static pmtlComputePipelineRef s_bakePipeline;
static bool s_bakeFailed;
static bool s_rasterFailed;        // low's map pass (RasterReady)
static unsigned s_rasterDraws;     // SHAR_SUN_LOG: casters drawn into the map
static unsigned s_bakedTexels;

static const char* const kBakeSource =
    "#version 460\n"
    "#extension GL_EXT_ray_query : require\n"
    "// the sun's baked map (vksun.cpp): a ray from above along each texel, the height of the first surface it meets.\n"
    "// The candidates of a ray are counted: on Apple GPUs some rays whose candidates are turned down never end\n"
    "// (glshaders.cpp, PMTL)\n"
    "layout(local_size_x = 8, local_size_y = 8) in;\n"
    "layout(binding = 0) uniform accelerationStructureEXT world;\n"
    "layout(std430, binding = 1) readonly buffer SunCasters { uvec4 sunCaster[]; };\n"
    "layout(std430, binding = 2) readonly buffer SunMasks { uint sunMask[]; };\n"
    "layout(std430, binding = 3) readonly buffer SunGeometry { uint sunGeometry[]; };\n"
    "layout(std430, binding = 4) writeonly buffer SunMap { float sunMap[]; };\n"
    "layout(push_constant) uniform Bake\n"
    "{\n"
    "    ivec4 rect;         // first texel, texels across and down\n"
    "    ivec2 level;        // level, texels across a level\n"
    "    vec2 texel;         // texel (m), the rays' start height\n"
    "    vec4 u, v;          // the plane's axes\n"
    "    vec4 sun;           // towards the sun; w: the rays' length\n"
    "} bake;\n"
    "vec2 SunUV(uint base, uint vertex)\n"
    "{\n"
    "    return vec2(uintBitsToFloat(sunGeometry[base + vertex * 2u]), uintBitsToFloat(sunGeometry[base + vertex * 2u + 1u]));\n"
    "}\n"
    "// as glshaders.cpp's: a candidate hit on an alpha-tested caster counts where its alpha test passes\n"
    "// a hit's caster: the instance's id, or through the merged world's table (mtlsun.mm MergeWorld)\n"
    "int SunId(int id, int geometry)\n"
    "{\n"
    "    return (id & 0x40000000) != 0 ? int(sunGeometry[uint(id & 0x3fffffff) + uint(geometry)]) : id;\n"
    "}\n"
    "#define SUN_ID(q, c) SunId(rayQueryGetIntersectionInstanceCustomIndexEXT(q, c), rayQueryGetIntersectionGeometryIndexEXT(q, c))\n"
    "bool SunOpaque(int caster, int primitive, vec2 b)\n"
    "{\n"
    "    uvec4 c = sunCaster[caster];\n"
    "    uint t = c.y + uint(primitive) * 3u;\n"
    "    vec2 uv = SunUV(c.x, sunGeometry[t]) * (1.0 - b.x - b.y) + SunUV(c.x, sunGeometry[t + 1u]) * b.x +\n"
    "              SunUV(c.x, sunGeometry[t + 2u]) * b.y;\n"
    "    uvec2 texel = uvec2(ivec2(floor(fract(uv) * 64.0)) & 63);\n"
    "    uint i = (c.z & 0xffffu) * 4096u + texel.y * 64u + texel.x;\n"
    "    float alpha = float((sunMask[i >> 2] >> ((i & 3u) * 8u)) & 255u) / 255.0;\n"
    "    float ref = uintBitsToFloat(c.w);\n"
    "    return (c.z >> 16) == 4u ? alpha > ref : alpha >= ref;\n"
    "}\n"
    "void main()\n"
    "{\n"
    "    uvec2 g = gl_GlobalInvocationID.xy;\n"
    "    if(g.x >= uint(bake.rect.z) || g.y >= uint(bake.rect.w))\n"
    "        return;\n"
    "    ivec2 i = bake.rect.xy + ivec2(g);\n"
    "    vec2 p = (vec2(i) + 0.5) * bake.texel.x;\n"
    "    vec3 origin = bake.u.xyz * p.x + bake.v.xyz * p.y + bake.sun.xyz * bake.texel.y;\n"
    "    rayQueryEXT q;\n"
    "    rayQueryInitializeEXT(q, world, gl_RayFlagsNoneEXT, 0xff, origin, 0.0, -bake.sun.xyz, bake.sun.w);\n"
    "    for(int guard = 0; guard < 64 && rayQueryProceedEXT(q); guard++)\n"
    "    {\n"
    "        if(SunOpaque(SUN_ID(q, false),\n"
    "                     rayQueryGetIntersectionPrimitiveIndexEXT(q, false),\n"
    "                     rayQueryGetIntersectionBarycentricsEXT(q, false)))\n"
    "            rayQueryConfirmIntersectionEXT(q);\n"
    "    }\n"
    "    float h = rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT ? -1e30 :\n"
    "              bake.texel.y - rayQueryGetIntersectionTEXT(q, true);\n"
    "    int n = bake.level.y;\n"
    "    sunMap[(bake.level.x * n + (i.y & (n - 1))) * n + (i.x & (n - 1))] = h;\n"
    "}\n";

struct BakePush
{
    int rect[4];
    int level[2];
    float texel[2];
    float u[4], v[4], sun[4];
};

// a compute program over the bake's arguments (the world's scene at buffer 0, the casters' table, masks, geometry and
// the map at 1-4, the push constants at PMTL_BUFFER_PUSH); nil when it cannot be made
static id<MTLComputePipelineState> MakeCompute(const char* name, const char* source)
{
    unsigned* words = NULL;
    size_t count = 0;
    char* log = NULL;
    bool ok = shar_spirv_compile(name, 2, source, &words, &count, &log) != 0;
    if(log)
        fprintf(stderr, "PDDI: %s\n", log);
    id<MTLFunction> function = ok ? g_pmtl->NewFunction(name, words, count, 2, NULL, NULL) : nil;
    shar_spirv_free(words);
    shar_spirv_free(log);
    if(!function)
        return nil;
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline = [g_pmtl->Device() newComputePipelineStateWithFunction:function error:&error];
    if(!pipeline)
        fprintf(stderr, "PDDI: %s: %s\n", name, error ? [[error localizedDescription] UTF8String] : "no pipeline");
    return pipeline;
}

static bool BakeReady()
{
    if(!s_bakePipeline && !s_bakeFailed)
    {
        s_bakePipeline = pmtlKeep(MakeCompute("sun bake", kBakeSource));
        s_bakeFailed = !s_bakePipeline;
        if(s_bakeFailed)
            fprintf(stderr, "PDDI: cannot make the sun's bake: every shadow ray traced per pixel\n");
    }
    return s_bakePipeline != nil;
}

static bool Baking();

static const char* const kSkySource =
    "#version 460\n"
    "#extension GL_EXT_ray_query : require\n"
    "// the sky grid (vksun.cpp): per cell, the share of rays over the upper hemisphere (even in solid angle) from its\n"
    "// centre that leave the static world; hits nearer than the cell (the ground or a wall through it) ignored. Every\n"
    "// slot is looked at: traced when it holds another cell (the window moved), or in this frame's refresh slice\n"
    "layout(local_size_x = 64) in;\n"
    "layout(binding = 0) uniform accelerationStructureEXT world;\n"
    "layout(std430, binding = 1) readonly buffer SunCasters { uvec4 sunCaster[]; };\n"
    "layout(std430, binding = 2) readonly buffer SunMasks { uint sunMask[]; };\n"
    "layout(std430, binding = 3) readonly buffer SunGeometry { uint sunGeometry[]; };\n"
    "layout(std430, binding = 4) buffer SunMap { float sunMap[]; };\n"
    "layout(push_constant) uniform Sky\n"
    "{\n"
    "    ivec4 window;       // the grid's first cell (x, y, z); w: the refresh slice's first slot\n"
    "    ivec4 count;        // x: the slice's slots, y: rays per cell\n"
    "    vec4 size;          // x: cell (m), y: hits ignored nearer, z: the rays' length\n"
    "} sky;\n"
    "const ivec3 kCells = ivec3(128, 32, 128);\n"
    "const uint kBase = 16777216u;   // floats: after the map's 4 levels of 2048^2\n"
    "vec2 SunUV(uint base, uint vertex)\n"
    "{\n"
    "    return vec2(uintBitsToFloat(sunGeometry[base + vertex * 2u]), uintBitsToFloat(sunGeometry[base + vertex * 2u + 1u]));\n"
    "}\n"
    "// a hit's caster: the instance's id, or through the merged world's table (mtlsun.mm MergeWorld)\n"
    "int SunId(int id, int geometry)\n"
    "{\n"
    "    return (id & 0x40000000) != 0 ? int(sunGeometry[uint(id & 0x3fffffff) + uint(geometry)]) : id;\n"
    "}\n"
    "#define SUN_ID(q, c) SunId(rayQueryGetIntersectionInstanceCustomIndexEXT(q, c), rayQueryGetIntersectionGeometryIndexEXT(q, c))\n"
    "bool SunOpaque(int caster, int primitive, vec2 b)\n"
    "{\n"
    "    uvec4 c = sunCaster[caster];\n"
    "    uint t = c.y + uint(primitive) * 3u;\n"
    "    vec2 uv = SunUV(c.x, sunGeometry[t]) * (1.0 - b.x - b.y) + SunUV(c.x, sunGeometry[t + 1u]) * b.x +\n"
    "              SunUV(c.x, sunGeometry[t + 2u]) * b.y;\n"
    "    uvec2 texel = uvec2(ivec2(floor(fract(uv) * 64.0)) & 63);\n"
    "    uint i = (c.z & 0xffffu) * 4096u + texel.y * 64u + texel.x;\n"
    "    float alpha = float((sunMask[i >> 2] >> ((i & 3u) * 8u)) & 255u) / 255.0;\n"
    "    float ref = uintBitsToFloat(c.w);\n"
    "    return (c.z >> 16) == 4u ? alpha > ref : alpha >= ref;\n"
    "}\n"
    "void main()\n"
    "{\n"
    "    uint slot = gl_GlobalInvocationID.x;\n"
    "    uint total = uint(kCells.x * kCells.y * kCells.z);\n"
    "    if(slot >= total)\n"
    "        return;\n"
    "    ivec3 s = ivec3(slot % 128u, (slot / 128u) % 32u, slot / 4096u);\n"
    "    ivec3 c = sky.window.xyz + ((s - sky.window.xyz) & (kCells - 1));   // the window's cell in this slot\n"
    "    // which cell it holds (the slot is shared by cells 128 or 32 apart): exact as a float\n"
    "    float key = float(1 + (c.x & 255) + (c.y & 255) * 256 + (c.z & 255) * 65536);\n"
    "    if(sunMap[kBase + slot * 2u + 1u] == key && (slot - uint(sky.window.w)) % total >= uint(sky.count.x))\n"
    "        return;\n"
    "    vec3 origin = (vec3(c) + 0.5) * sky.size.x;\n"
    "    int rays = sky.count.y, open = 0;\n"
    "    float turn = 6.2831853 * fract(float(c.x * 73 + c.y * 151 + c.z * 311) * 0.6180340);\n"
    "    for(int r = 0; r < rays; r++)\n"
    "    {\n"
    "        float up = (float(r) + 0.5) / float(rays);\n"
    "        float out_ = sqrt(1.0 - up * up);\n"
    "        float a = float(r) * 2.3999632 + turn;\n"
    "        vec3 d = vec3(out_ * cos(a), up, out_ * sin(a));\n"
    "        rayQueryEXT q;\n"
    "        rayQueryInitializeEXT(q, world, gl_RayFlagsTerminateOnFirstHitEXT, 0xff, origin, sky.size.y, d, sky.size.z);\n"
    "        for(int guard = 0; guard < 64 && rayQueryProceedEXT(q); guard++)\n"
    "        {\n"
    "            if(SunOpaque(SUN_ID(q, false),\n"
    "                         rayQueryGetIntersectionPrimitiveIndexEXT(q, false),\n"
    "                         rayQueryGetIntersectionBarycentricsEXT(q, false)))\n"
    "                rayQueryConfirmIntersectionEXT(q);\n"
    "        }\n"
    "        open += int(rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT);\n"
    "    }\n"
    "    sunMap[kBase + slot * 2u] = float(open) / float(rays);\n"
    "    sunMap[kBase + slot * 2u + 1u] = key;\n"
    "}\n";

struct SkyPush
{
    int window[4];
    int count[4];
    float size[4];
};

static pmtlComputePipelineRef s_skyPipeline;
static bool s_skyFailed;
static bool s_skyCleared;       // the grid's keys zeroed (none held) once made
static unsigned s_skyCursor;    // the next slot to bake
static unsigned s_coverKnownCount;    // pmtlSunCover's answers held (SkyBake's)

static bool SkyReady()
{
    if(s_skyGrid[0] <= 0.0f)
        return false;
    if(!s_skyPipeline && !s_skyFailed)
    {
        s_skyPipeline = pmtlKeep(MakeCompute("sun sky", kSkySource));
        s_skyFailed = !s_skyPipeline;
        if(s_skyFailed)
            fprintf(stderr, "PDDI: cannot make the sun's sky grid: shadows under cover as in the open\n");
        s_version++;
    }
    return s_skyPipeline != nil;
}

void pmtlSunSky(float* sky)
{
    bool on = Mode() == 2 && Baking() && s_skyPipeline;
    sky[0] = on ? s_skyGrid[0] : 0.0f;
    sky[1] = s_skyGrid[1];
    sky[2] = s_skyGrid[2];
    sky[3] = s_skyGrid[3];
}

static bool Baking()
{
    return Mode() == 1 ? !s_rasterFailed : s_bake && !s_bakeFailed;
}

static bool RectEmpty(const MapRect& r)
{
    return r.x0 >= r.x1 || r.y0 >= r.y1;
}

static MapRect Intersect(const MapRect& a, const MapRect& b)
{
    MapRect r = { a.x0 > b.x0 ? a.x0 : b.x0, a.y0 > b.y0 ? a.y0 : b.y0, a.x1 < b.x1 ? a.x1 : b.x1, a.y1 < b.y1 ? a.y1 : b.y1 };
    if(RectEmpty(r))
        memset(&r, 0, sizeof(r));
    return r;
}

static float MapTexel(int level)
{
    return s_mapTexel * (float)(1 << level);
}

// the sun moved (or a level started): everything again
static void MapReset()
{
    const float* d = s_direction;
    float up[3] = { 0.0f, 1.0f, 0.0f };
    if(fabsf(d[1]) >= 0.99f)
    {
        up[0] = 1.0f;
        up[1] = 0.0f;
    }
    float* t = s_basis[0];
    float* b = s_basis[1];
    t[0] = up[1] * d[2] - up[2] * d[1];
    t[1] = up[2] * d[0] - up[0] * d[2];
    t[2] = up[0] * d[1] - up[1] * d[0];
    Normalise(t);
    b[0] = d[1] * t[2] - d[2] * t[1];
    b[1] = d[2] * t[0] - d[0] * t[2];
    b[2] = d[0] * t[1] - d[1] * t[0];
    memset(s_map, 0, sizeof(s_map));
    s_dirtyTiles = 0;
    s_bakedTicket = s_ticket;
    s_skyCleared = false;   // (a level started: the last one's cells)
    s_coverKnownCount = 0;
    s_version++;
}

// a caster's footprint to bake again (it came, went or changed): the tiles under it that are baked; its ticket
static unsigned MarkDirty(const Instance& in)
{
    float u = in.centre[0] * s_basis[0][0] + in.centre[1] * s_basis[0][1] + in.centre[2] * s_basis[0][2];
    float v = in.centre[0] * s_basis[1][0] + in.centre[1] * s_basis[1][1] + in.centre[2] * s_basis[1][2];
    for(int l = 0; l < kMapLevels; l++)
    {
        MapLevel& m = s_map[l];
        float texel = MapTexel(l);
        MapRect f = { (int)floorf((u - in.radius) / texel) - 1, (int)floorf((v - in.radius) / texel) - 1,
                      (int)ceilf((u + in.radius) / texel) + 1, (int)ceilf((v + in.radius) / texel) + 1 };
        f = Intersect(f, m.valid);      // (the strips not baked yet will see it)
        if(RectEmpty(f))
            continue;
        for(int ty = f.y0 >> 6; ty <= (f.y1 - 1) >> 6; ty++)
            for(int tx = f.x0 >> 6; tx <= (f.x1 - 1) >> 6; tx++)
            {
                int slot = (ty & (kMapTiles - 1)) * kMapTiles + (tx & (kMapTiles - 1));
                if(m.dirty[slot] && m.tile[slot][0] == tx && m.tile[slot][1] == ty)
                    continue;
                s_dirtyTiles += !m.dirty[slot];
                m.dirty[slot] = true;
                m.tile[slot][0] = tx;
                m.tile[slot][1] = ty;
            }
    }
    return ++s_ticket;
}

//-----------------------------------------------------------------------------
// Low (Mode 1): the map rasterised, for devices without ray queries
//-----------------------------------------------------------------------------
// The same map, strips and tiles as the bake above; a chunk of a level's texels (up to kRasterRows rows) is drawn as
// the sun sees it: an orthographic depth pass of the world's instances whose footprint touches it (depth from the
// rays' start height down, over the bake's ray length), then a compute pass turns the depth into the map's heights.
// Alpha-tested casters discard where their mask does.

static const int kRasterRows = 512;
static const float kRasterLength = 4000.0f;     // as the bake's rays
static const unsigned kRasterChunks = 16;       // chunks a frame at most (each draws the casters over it)
static const unsigned kRasterFormat = 252;      // MTLPixelFormatDepth32Float
static pmtlImage s_rasterDepth;
static pmtlRenderPipelineRef s_rasterPipelines[2];      // opaque, alpha-tested
static pmtlDepthStencilRef s_rasterDepthState;
static pmtlComputePipelineRef s_copyPipeline;

static const char* const kRasterVertex =
    "// the sun's map rasterised (vksun.cpp): object -> the chunk's texels, depth down from the rays' start\n"
    "layout(location = 0) in vec3 aPosition;\n"
    "#ifdef ALPHA\n"
    "layout(location = 1) in vec2 aUV;\n"
    "layout(location = 0) out vec2 vUV;\n"
    "#endif\n"
    "layout(push_constant) uniform Raster { mat4 transform; uvec4 test; } raster;\n"
    "void main()\n"
    "{\n"
    "#ifdef ALPHA\n"
    "    vUV = aUV;\n"
    "#endif\n"
    "    gl_Position = raster.transform * vec4(aPosition, 1.0);\n"
    "}\n";

static const char* const kRasterFragment =
    "#version 450\n"
    "// an alpha-tested caster: through where its alpha test fails (test: mask, compare, alpha ref)\n"
    "layout(location = 0) in vec2 vUV;\n"
    "layout(std430, binding = 0) readonly buffer SunMasks { uint sunMask[]; };\n"
    "layout(push_constant) uniform Raster { mat4 transform; uvec4 test; } raster;\n"
    "void main()\n"
    "{\n"
    "    uvec2 texel = uvec2(ivec2(floor(fract(vUV) * 64.0)) & 63);\n"
    "    uint i = raster.test.x * 4096u + texel.y * 64u + texel.x;\n"
    "    float alpha = float((sunMask[i >> 2] >> ((i & 3u) * 8u)) & 255u) / 255.0;\n"
    "    float ref = uintBitsToFloat(raster.test.z);\n"
    "    if(!(raster.test.y == 4u ? alpha > ref : alpha >= ref))\n"
    "        discard;\n"
    "}\n";

// Metal Shading Language: the GLSL one samples the depth as a colour texture, which Metal refuses for a depth format
static const char* const kCopySource =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "// the rasterised chunk's depth -> the map's heights (-1e30: nothing)\n"
    "struct Copy\n"
    "{\n"
    "    int4 rect;          // first texel, texels across and down\n"
    "    int2 level;         // level, texels across a level\n"
    "    float2 height;      // the rays' start height, depth 1's distance below it\n"
    "};\n"
    "kernel void sun_copy(depth2d<float, access::read> depth [[texture(0)]], device float* sunMap [[buffer(1)]],\n"
    "                     constant Copy& copy [[buffer(14)]], uint3 g [[thread_position_in_grid]])\n"
    "{\n"
    "    if(g.x >= uint(copy.rect.z) || g.y >= uint(copy.rect.w))\n"
    "        return;\n"
    "    float d = depth.read(g.xy);\n"
    "    int2 i = copy.rect.xy + int2(g.xy);\n"
    "    int n = copy.level.y;\n"
    "    sunMap[(copy.level.x * n + (i.y & (n - 1))) * n + (i.x & (n - 1))] = d >= 1.0 ? -1e30 :\n"
    "                                                                        copy.height.x - d * copy.height.y;\n"
    "}\n";

struct RasterPush
{
    float transform[16];        // column-major
    unsigned test[4];           // mask, compare, alpha ref (bits)
};

struct CopyPush
{
    int rect[4];
    int level[2];
    float height[2];
};

// flip: Vulkan draws the chunk with a positive viewport height (clip y down the rows)
static id<MTLFunction> Function(const char* name, int stage, const char* source)
{
    unsigned* words = NULL;
    size_t count = 0;
    char* log = NULL;
    bool ok = shar_spirv_compile(name, stage, source, &words, &count, &log) != 0;
    if(log)
        fprintf(stderr, "PDDI: %s\n", log);
    shar_msl_options options;
    memset(&options, 0, sizeof(options));
    options.flipVertexY = stage == 0;
    id<MTLFunction> function = ok ? g_pmtl->NewFunction(name, words, count, stage, &options, NULL) : nil;
    shar_spirv_free(words);
    shar_spirv_free(log);
    return function;
}

static id<MTLRenderPipelineState> MakeRasterPipeline(bool alpha)
{
    char source[2048];
    snprintf(source, sizeof(source), "#version 450\n%s%s", alpha ? "#define ALPHA 1\n" : "", kRasterVertex);
    id<MTLFunction> vertex = Function("sun map vertex", 0, source);
    id<MTLFunction> fragment = alpha ? Function("sun map fragment", 1, kRasterFragment) : nil;
    if(!vertex || (alpha && !fragment))
        return nil;
    MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = vertex;
    d.fragmentFunction = fragment;      // none: depth only
    d.depthAttachmentPixelFormat = (MTLPixelFormat)kRasterFormat;
    d.rasterSampleCount = 1;
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    // positions, and UVs for the alpha-tested, each from a buffer of its own
    MTLVertexDescriptor* v = [MTLVertexDescriptor vertexDescriptor];
    v.attributes[0].format = MTLVertexFormatFloat3;
    v.attributes[0].bufferIndex = PMTL_BUFFER_VERTEX;
    v.layouts[PMTL_BUFFER_VERTEX].stride = 12;
    if(alpha)
    {
        v.attributes[1].format = MTLVertexFormatFloat2;
        v.attributes[1].bufferIndex = PMTL_BUFFER_VERTEX + 1;
        v.layouts[PMTL_BUFFER_VERTEX + 1].stride = 8;
    }
    d.vertexDescriptor = v;
    NSError* error = nil;
    id<MTLRenderPipelineState> pipeline = [g_pmtl->Device() newRenderPipelineStateWithDescriptor:d error:&error];
    if(!pipeline)
        fprintf(stderr, "PDDI: sun map pipeline: %s\n", error ? [[error localizedDescription] UTF8String] : "");
    return pipeline;
}

static bool MakeRaster()
{
    if(!g_pmtl->CreateImage(kMapSize, kRasterRows, 1, kRasterFormat, 1, PMTL_USAGE_TARGET | PMTL_USAGE_SAMPLED,
                            &s_rasterDepth))
        return false;
    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLess;
    ds.depthWriteEnabled = YES;
    s_rasterDepthState = pmtlKeep([g_pmtl->Device() newDepthStencilStateWithDescriptor:ds]);
    s_rasterPipelines[0] = pmtlKeep(MakeRasterPipeline(false));
    s_rasterPipelines[1] = pmtlKeep(MakeRasterPipeline(true));
    if(!s_rasterDepthState || !s_rasterPipelines[0] || !s_rasterPipelines[1])
        return false;
    id<MTLFunction> copy = g_pmtl->NewFunctionFromSource("sun map copy", kCopySource, "sun_copy");
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline = copy ? [g_pmtl->Device() newComputePipelineStateWithFunction:copy error:&error] : nil;
    s_copyPipeline = pmtlKeep(pipeline);
    return s_copyPipeline != nil;
}

static bool RasterReady()
{
    if(!s_copyPipeline && !s_rasterFailed)
    {
        s_rasterFailed = !MakeRaster();
        if(s_rasterFailed)
            fprintf(stderr, "PDDI: cannot make the sun's map pass: no low shadows\n");
    }
    return s_copyPipeline != nil;
}

static void DestroyRaster()
{
    g_pmtl->DestroyNow(s_rasterDepth);
    for(int i = 0; i < 2; i++)
        pmtlDrop(s_rasterPipelines[i]);
    pmtlDrop(s_copyPipeline);
    pmtlDrop(s_rasterDepthState);
    memset(s_rasterPipelines, 0, sizeof(s_rasterPipelines));
    s_copyPipeline = nil;
    s_rasterDepthState = nil;
    s_rasterFailed = false;
}

// rows from the top of r rasterised (up to the budget's texels, at least one row); they come off r. The budget used:
// at least a kRasterChunks'th of the frame's, as each chunk draws every caster over it.
static unsigned RasterRows(id<MTLCommandBuffer> cmd, int level, MapRect& r, unsigned budget, float top)
{
    pmtlBufferRef buffers[4];
    if(!pmtlSunBuffers(buffers))
        return budget;
    int across = r.x1 - r.x0;
    int rows = (int)(budget / (unsigned)across);
    rows = rows < 1 ? 1 : rows > r.y1 - r.y0 ? r.y1 - r.y0 : rows;
    rows = rows > kRasterRows ? kRasterRows : rows;

    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
    pass.depthAttachment.texture = s_rasterDepth.texture;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionStore;
    pass.depthAttachment.clearDepth = 1.0;
    id<MTLRenderCommandEncoder> encoder = [cmd renderCommandEncoderWithDescriptor:pass];
    MTLViewport viewport = { 0.0, 0.0, (double)across, (double)rows, 0.0, 1.0 };
    MTLScissorRect scissor = { 0, 0, (NSUInteger)across, (NSUInteger)rows };
    [encoder setViewport:viewport];
    [encoder setScissorRect:scissor];
    [encoder setDepthStencilState:s_rasterDepthState];
    [encoder setCullMode:MTLCullModeNone];
    [encoder setFragmentBuffer:buffers[1] offset:0 atIndex:0];      // the masks

    // world -> clip: x, y across the chunk's texels on the sun's plane, depth down from top
    double texel = MapTexel(level);
    double world[3][4];
    for(int k = 0; k < 3; k++)
    {
        world[0][k] = s_basis[0][k] / (texel * across) * 2.0;
        world[1][k] = s_basis[1][k] / (texel * rows) * 2.0;
        world[2][k] = -s_direction[k] / kRasterLength;
    }
    world[0][3] = -(double)r.x0 * 2.0 / across - 1.0;
    world[1][3] = -(double)r.y0 * 2.0 / rows - 1.0;
    world[2][3] = top / kRasterLength;
    // the chunk on the plane (m), for the casters' footprints
    float u0 = (float)(r.x0 * texel), u1 = (float)((r.x0 + across) * texel);
    float v0 = (float)(r.y0 * texel), v1 = (float)((r.y0 + rows) * texel);
    int bound = -1;
    for(unsigned i = 0; i < s_instanceCount; i++)
    {
        const Instance& in = s_instances[i];
        const Blas& b = s_blas[in.id];
        if(!in.world || !b.mesh.buffer)
            continue;
        float u = in.centre[0] * s_basis[0][0] + in.centre[1] * s_basis[0][1] + in.centre[2] * s_basis[0][2];
        float v = in.centre[0] * s_basis[1][0] + in.centre[1] * s_basis[1][1] + in.centre[2] * s_basis[1][2];
        if(u + in.radius < u0 || u - in.radius > u1 || v + in.radius < v0 || v - in.radius > v1)
            continue;
        bool alpha = b.meshMask >= 0;
        if(bound != (int)alpha)
        {
            [encoder setRenderPipelineState:s_rasterPipelines[alpha]];
            bound = alpha;
        }
        RasterPush pc;
        for(int row = 0; row < 3; row++)
        {
            for(int c = 0; c < 4; c++)
            {
                double sum = c == 3 ? world[row][3] : 0.0;
                for(int k = 0; k < 3; k++)
                    sum += world[row][k] * in.transform[k * 4 + c];
                pc.transform[c * 4 + row] = (float)sum;
            }
        }
        pc.transform[3] = pc.transform[7] = pc.transform[11] = 0.0f;
        pc.transform[15] = 1.0f;
        pc.test[0] = alpha ? (unsigned)b.meshMask : 0u;
        pc.test[1] = (unsigned)b.meshCompare;
        memcpy(&pc.test[2], &b.meshRef, 4);
        pc.test[3] = 0;
        [encoder setVertexBytes:&pc length:sizeof(pc) atIndex:PMTL_BUFFER_PUSH];
        size_t positions = (size_t)b.meshVertices * 12, uvs = alpha ? (size_t)b.meshVertices * 8 : 0;
        [encoder setVertexBuffer:b.mesh.buffer offset:0 atIndex:PMTL_BUFFER_VERTEX];
        if(alpha)
        {
            [encoder setFragmentBytes:&pc length:sizeof(pc) atIndex:PMTL_BUFFER_PUSH];
            [encoder setVertexBuffer:b.mesh.buffer offset:positions atIndex:PMTL_BUFFER_VERTEX + 1];
        }
        [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:b.meshTriangles * 3
                             indexType:MTLIndexTypeUInt32 indexBuffer:b.mesh.buffer indexBufferOffset:positions + uvs];
        s_rasterDraws++;
    }
    [encoder endEncoding];

    id<MTLComputeCommandEncoder> compute = [cmd computeCommandEncoder];
    [compute setComputePipelineState:s_copyPipeline];
    [compute setTexture:s_rasterDepth.texture atIndex:0];
    [compute setBuffer:buffers[3] offset:0 atIndex:1];      // the map
    CopyPush cp = { { r.x0, r.y0, across, rows }, { level, kMapSize }, { top, kRasterLength } };
    [compute setBytes:&cp length:sizeof(cp) atIndex:PMTL_BUFFER_PUSH];
    [compute dispatchThreadgroups:MTLSizeMake((unsigned)(across + 7) / 8, (unsigned)(rows + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [compute endEncoding];
    r.y0 += rows;
    s_bakedTexels += (unsigned)(across * rows);
    unsigned used = (unsigned)(across * rows), least = s_bakeBudget / kRasterChunks;
    return used > least ? used : least;
}

// each level's window round the camera, moved when it is an eighth of the way off; what came in is to bake
static void MapPlace()
{
    const float* e = s_worldEye;
    float u = e[12] * s_basis[0][0] + e[13] * s_basis[0][1] + e[14] * s_basis[0][2];
    float v = e[12] * s_basis[1][0] + e[13] * s_basis[1][1] + e[14] * s_basis[1][2];
    for(int l = 0; l < kMapLevels; l++)
    {
        MapLevel& m = s_map[l];
        int x = (int)floorf(u / MapTexel(l)) - kMapSize / 2;
        int y = (int)floorf(v / MapTexel(l)) - kMapSize / 2;
        if(m.placed && abs(x - m.window.x0) <= kMapSize / 8 && abs(y - m.window.y0) <= kMapSize / 8)
            continue;
        MapRect w = { x, y, x + kMapSize, y + kMapSize };
        if(m.placed)
            m.valid = Intersect(m.valid, w);
        m.window = w;
        m.placed = true;
        m.stripCount = 0;
        const MapRect& o = m.valid;
        if(RectEmpty(o))
            m.strips[m.stripCount++] = w;
        else
        {
            MapRect below = { w.x0, w.y0, w.x1, o.y0 }, above = { w.x0, o.y1, w.x1, w.y1 };
            MapRect left = { w.x0, o.y0, o.x0, o.y1 }, right = { o.x1, o.y0, w.x1, o.y1 };
            const MapRect* parts[4] = { &below, &above, &left, &right };
            for(int i = 0; i < 4; i++)
                if(!RectEmpty(*parts[i]))
                    m.strips[m.stripCount++] = *parts[i];
        }
        s_version++;
    }
}

static bool BakeWork()
{
    for(int l = 0; l < kMapLevels; l++)
        if(s_map[l].stripCount)
            return true;
    return s_dirtyTiles != 0;
}

// rows from the top of r, up to the budget's texels (at least one row); they come off r. Budget used (texels baked;
// low: RasterRows's). compute: the bake's encoder (rays), nil in low (cmd: passes of its own).
static unsigned BakeRows(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> compute, int level, MapRect& r,
                         unsigned budget, float top)
{
    if(!compute)
        return RasterRows(cmd, level, r, budget, top);
    int across = r.x1 - r.x0;
    int rows = (int)(budget / (unsigned)across);
    rows = rows < 1 ? 1 : rows > r.y1 - r.y0 ? r.y1 - r.y0 : rows;
    BakePush pc;
    pc.rect[0] = r.x0;
    pc.rect[1] = r.y0;
    pc.rect[2] = across;
    pc.rect[3] = rows;
    pc.level[0] = level;
    pc.level[1] = kMapSize;
    pc.texel[0] = MapTexel(level);
    pc.texel[1] = top;
    for(int k = 0; k < 3; k++)
    {
        pc.u[k] = s_basis[0][k];
        pc.v[k] = s_basis[1][k];
        pc.sun[k] = s_direction[k];
    }
    pc.u[3] = pc.v[3] = 0.0f;
    pc.sun[3] = 4000.0f;
    [compute setBytes:&pc length:sizeof(pc) atIndex:PMTL_BUFFER_PUSH];
    [compute dispatchThreadgroups:MTLSizeMake((unsigned)(across + 7) / 8, (unsigned)(rows + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    r.y0 += rows;
    s_bakedTexels += (unsigned)(across * rows);
    return (unsigned)(across * rows);
}

// the bake's and the sky grid's arguments: the world's scene, the casters' table, masks, geometry, the map
static void BindBake(id<MTLComputeCommandEncoder> compute, id<MTLAccelerationStructure> world, const pmtlBufferRef* buffers,
                     id<MTLComputePipelineState> pipeline)
{
    [compute setComputePipelineState:pipeline];
    [compute setAccelerationStructure:world atBufferIndex:0];
    for(int i = 0; i < 4; i++)
        [compute setBuffer:buffers[i] offset:0 atIndex:1 + i];
}

// compute: the rays' encoder, the static world's scene bound (BindBake); nil: low (rasterised, passes on cmd)
static void Bake(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> compute)
{
    // the rays start well above the camera
    const float* e = s_worldEye;
    float top = e[12] * s_direction[0] + e[13] * s_direction[1] + e[14] * s_direction[2] + 2000.0f;
    unsigned budget = s_bakeBudget;
    for(int l = 0; l < kMapLevels; l++)
    {
        MapLevel& m = s_map[l];
        while(budget && m.stripCount)
        {
            MapRect& r = m.strips[m.stripCount - 1];
            unsigned done = BakeRows(cmd, compute, l, r, budget, top);
            budget -= done < budget ? done : budget;
            if(RectEmpty(r))
                m.stripCount--;
        }
        if(m.placed && m.stripCount == 0 && memcmp(&m.valid, &m.window, sizeof(MapRect)) != 0)
        {
            m.valid = m.window;
            s_version++;
        }
    }
    // dirty tiles in the window, runs of them along a row baked together
    for(int l = 0; l < kMapLevels && budget && s_dirtyTiles; l++)
    {
        MapLevel& m = s_map[l];
        for(int slot = 0; slot < kMapTiles * kMapTiles; slot++)
        {
            if(!m.dirty[slot])
                continue;
            int tx = m.tile[slot][0], ty = m.tile[slot][1];
            MapRect t = { tx << 6, ty << 6, (tx + 1) << 6, (ty + 1) << 6 };
            if(!RectEmpty(Intersect(t, m.window)))
            {
                if(!budget)
                    continue;
                int next = tx + 1;
                for(;;)
                {
                    int s2 = (ty & (kMapTiles - 1)) * kMapTiles + (next & (kMapTiles - 1));
                    if(next - tx >= kMapTiles || !m.dirty[s2] || m.tile[s2][0] != next || m.tile[s2][1] != ty)
                        break;
                    m.dirty[s2] = false;
                    s_dirtyTiles--;
                    next++;
                }
                t.x1 = next << 6;
                t = Intersect(t, m.window);
                while(!RectEmpty(t))
                {
                    unsigned done = BakeRows(cmd, compute, l, t, kMapTile * (t.x1 - t.x0), top);
                    budget -= done < budget ? done : budget;
                }
            }
            m.dirty[slot] = false;
            s_dirtyTiles--;
        }
    }
    if(!s_dirtyTiles)
        s_bakedTicket = s_ticket;
}

// the next s_skyBudget slots of the sky grid round the camera, through the static world's scene (built). The grid's
// keys were zeroed before (pmtlSunEndFrame, s_skyCleared).
static void SkyBake(id<MTLComputeCommandEncoder> compute, id<MTLAccelerationStructure> world, const pmtlBufferRef* buffers)
{
    BindBake(compute, world, buffers, s_skyPipeline);
    SkyPush pc;
    for(int k = 0; k < 3; k++)
        pc.window[k] = (int)floorf(s_worldEye[12 + k] / s_skyGrid[0]) - kSkyCells[k] / 2;
    pc.window[3] = (int)s_skyCursor;
    pc.count[0] = (int)s_skyBudget;
    pc.count[1] = s_skyRays;
    pc.count[2] = pc.count[3] = 0;
    pc.size[0] = s_skyGrid[0];
    pc.size[1] = 0.75f * s_skyGrid[0];
    pc.size[2] = s_skyReach;
    pc.size[3] = 0.0f;
    [compute setBytes:&pc length:sizeof(pc) atIndex:PMTL_BUFFER_PUSH];
    [compute dispatchThreadgroups:MTLSizeMake(kSkyCount / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    s_skyCursor = (s_skyCursor + s_skyBudget) % kSkyCount;
}

// the game's blobs under cover (pmtlSunCover): the grid's 8 cells round each place asked about this frame, copied back
// with the frame; answered from the frame in flight's copy when it comes round again
static const unsigned kCoverAsks = 128;
static const float kCoverMatch = 3.0f;              // an answer's place to the asker's (m): it moved since
static float s_coverAsk[kCoverAsks][3];             // this frame's
static unsigned s_coverAskCount;
static float s_coverAsked[pmtlFrames][kCoverAsks][3];    // copied in each frame in flight
static unsigned s_coverAskedCount[pmtlFrames];
static pmtlBuffer s_coverReadback[pmtlFrames];
static float s_coverKnown[kCoverAsks][4];           // the latest answers: the place, its cover

static bool SkyOn()
{
    return Mode() == 2 && Baking() && s_skyPipeline && s_skyGrid[0] > 0.0f;
}

// the cells round p that the draws' SunSkyOpen reads (n up, from 0.5 cell above the ground)
static void CoverCells(const float* p, int c0[3], float f[3])
{
    for(int k = 0; k < 3; k++)
    {
        float g = (p[k] + (k == 1 ? 0.5f * s_skyGrid[0] : 0.0f)) / s_skyGrid[0] - 0.5f;
        c0[k] = (int)floorf(g);
        f[k] = g - (float)c0[k];
    }
}

static unsigned CoverSlot(int x, int y, int z)
{
    return (unsigned)(((z & 127) * 32 + (y & 31)) * 128 + (x & 127));
}

// this frame's asks, the cells copied after the grid's bake
static void CoverCopy(id<MTLBlitCommandEncoder> blit, unsigned f)
{
    s_coverAskedCount[f] = 0;
    if(!s_coverAskCount)
        return;
    if(!s_coverReadback[f].buffer && !g_pmtl->CreateBuffer((size_t)kCoverAsks * 64, true, &s_coverReadback[f]))
        return;
    for(unsigned q = 0; q < s_coverAskCount; q++)
    {
        int c0[3];
        float t[3];
        CoverCells(s_coverAsk[q], c0, t);
        for(int k = 0; k < 8; k++)
            [blit copyFromBuffer:s_mapBuffer.buffer
                    sourceOffset:kMapBytes + (size_t)CoverSlot(c0[0] + (k & 1), c0[1] + ((k >> 1) & 1), c0[2] + (k >> 2)) * 8
                        toBuffer:s_coverReadback[f].buffer destinationOffset:(size_t)(q * 8 + k) * 8 size:8];
    }
    memcpy(s_coverAsked[f], s_coverAsk, s_coverAskCount * sizeof(s_coverAsk[0]));
    s_coverAskedCount[f] = s_coverAskCount;
}

// the frame in flight's copy (that frame is done) as answers, weighed as SunSkyOpen and SunShade do
static void CoverRead(unsigned f)
{
    if(!s_coverAskedCount[f])
        return;
    const float* cells = (const float*)s_coverReadback[f].mapped;
    float size = s_skyGrid[0];
    s_coverKnownCount = s_coverAskedCount[f];
    for(unsigned q = 0; q < s_coverKnownCount; q++)
    {
        const float* p = s_coverAsked[f][q];
        int c0[3];
        float t[3];
        CoverCells(p, c0, t);
        float sum = 0.0f, weight = 0.0f;
        for(int k = 0; k < 8; k++)
        {
            int o[3] = { k & 1, (k >> 1) & 1, k >> 2 };
            int c[3] = { c0[0] + o[0], c0[1] + o[1], c0[2] + o[2] };
            if(((float)c[1] + 0.5f) * size - p[1] <= 0.0f)
                continue;       // under the ground
            const float* cell = cells + (q * 8 + k) * 2;
            if(cell[1] != (float)(1 + (c[0] & 255) + (c[1] & 255) * 256 + (c[2] & 255) * 65536))
                continue;
            float w = (o[0] ? t[0] : 1.0f - t[0]) * (o[1] ? t[1] : 1.0f - t[1]) * (o[2] ? t[2] : 1.0f - t[2]);
            sum += w * cell[0];
            weight += w;
        }
        float cover = 0.0f;     // (not baked: the draws shade as in the open)
        if(weight > 0.0f)
        {
            float x = (sum / weight - s_skyGrid[1]) / (s_skyGrid[2] - s_skyGrid[1]);
            x = x < 0.0f ? 0.0f : x > 1.0f ? 1.0f : x;
            cover = 1.0f - x * x * (3.0f - 2.0f * x);   // SunShade's share of the shade, the other way round
        }
        memcpy(s_coverKnown[q], p, sizeof(s_coverAsk[0]));
        s_coverKnown[q][3] = cover;
    }
    s_coverAskedCount[f] = 0;
}

float pmtlSunCover(const float* p)
{
    if(!SkyOn())
        return 0.0f;
    if(s_coverAskCount < kCoverAsks)
        memcpy(s_coverAsk[s_coverAskCount++], p, sizeof(s_coverAsk[0]));
    float best = kCoverMatch * kCoverMatch, cover = 0.0f;
    for(unsigned i = 0; i < s_coverKnownCount; i++)
    {
        const float* k = s_coverKnown[i];
        float d = (k[0] - p[0]) * (k[0] - p[0]) + (k[1] - p[1]) * (k[1] - p[1]) + (k[2] - p[2]) * (k[2] - p[2]);
        if(d < best)
        {
            best = d;
            cover = k[3];
        }
    }
    return cover;
}

// a baked caster that should be drawn (near, in view): not drawn for kMissingFrames, it has gone (knocked down)
static bool InView(const Instance& in)
{
    if(!s_viewProjectionSet)
        return false;
    const float* e = s_worldEye;
    float d[3] = { in.centre[0] - e[12], in.centre[1] - e[13], in.centre[2] - e[14] };
    float x = d[0] * e[0] + d[1] * e[1] + d[2] * e[2];
    float y = d[0] * e[4] + d[1] * e[5] + d[2] * e[6];
    float depth = -(d[0] * e[8] + d[1] * e[9] + d[2] * e[10]);     // GL eye space looks down -z
    if(depth < in.radius + 1.0f || depth > kMissingRange)
        return false;
    float px = s_worldProjection[0], py = s_worldProjection[5];
    return (fabsf(x) + in.radius) * px < depth && (fabsf(y) + in.radius) * py < depth;
}

void pmtlSunMap(float* windows, float* info)
{
    bool low = Mode() == 1;
    bool on = Baking() && (low ? s_copyPipeline != nil : s_bakePipeline != nil);
    for(int l = 0; l < kMapLevels; l++)
    {
        const MapRect& r = s_map[l].valid;
        windows[l * 4] = on ? (float)r.x0 : 0.0f;
        windows[l * 4 + 1] = on ? (float)r.y0 : 0.0f;
        windows[l * 4 + 2] = on ? (float)r.x1 : 0.0f;
        windows[l * 4 + 3] = on ? (float)r.y1 : 0.0f;
    }
    info[0] = s_mapTexel;
    info[1] = (float)kMapSize;
    info[2] = on ? 1.0f : 0.0f;
    info[3] = low ? 1.0f : 0.0f;      // low: the map alone, no rays
}

//-----------------------------------------------------------------------------
// The static world as one structure
//-----------------------------------------------------------------------------

// The world's casters are the game's draws: meshes batched by material, many of them hundreds of metres across and
// lying over one another. As instances of a top level a ray goes down into every one whose box it starts in (dozens,
// whatever its length): 20 ms a frame for the few rays the map's edges ask for. So the world's instances are also
// built into one bottom level, a geometry each with its transform: one hierarchy over all the triangles. The world's
// top level then holds that one and, each on its own, the instances that came since (streamed in), until the next
// merge. A hit's caster: the merged instance's user id is kMergedId | the offset in sunGeometry of a table, geometry
// index -> caster (glshaders.cpp SUN_ID).
static const unsigned kMergedId = 0x40000000;
static const unsigned kMergeFrames = 30;        // frames between merges while instances keep coming

struct Merged
{
    pmtlAccelRef as;
    unsigned long long address;
    unsigned table, tableWords;         // in s_geometry
    unsigned oldTable, oldTableWords;   // the one before: the frames in flight may still read it
    unsigned count;                     // the instances in it
    unsigned generation;                // their Instance::merged
    unsigned frame;                     // s_frame it was made in
};

static Merged s_merged;

static void DropMerged()
{
    g_pmtl->RetireObject(s_merged.as);
    s_merged.as = nil;
    s_merged.address = 0;
    if(s_merged.oldTableWords)
        GeometryFree(s_merged.oldTable, s_merged.oldTableWords);
    s_merged.oldTable = s_merged.table;
    s_merged.oldTableWords = s_merged.tableWords;
    s_merged.table = s_merged.tableWords = 0;
    s_merged.count = 0;
    s_merged.generation++;
    s_merged.frame = s_frame;
}

// the world's instances as they are now into a new structure, read from the next frame on
static void MergeWorld()
{
    unsigned n = 0;
    for(unsigned i = 0; i < s_instanceCount; i++)
    {
        const Instance& in = s_instances[i];
        n += in.world && s_blas[in.id].live && s_blas[in.id].input && s_blas[in.id].inputTriangles;
    }
    if(n == 0)
    {
        DropMerged();
        return;
    }
    unsigned table;
    if(!GeometryAlloc(n, &table))
        return;
    id<MTLDevice> device = g_pmtl->Device();
    id<MTLBuffer> transforms = [device newBufferWithLength:(size_t)n * sizeof(MTLPackedFloat4x3)
                                                   options:MTLResourceStorageModeShared];
    if(!transforms)
    {
        GeometryFree(table, n);
        return;
    }
    MTLPackedFloat4x3* matrices = (MTLPackedFloat4x3*)[transforms contents];
    unsigned* casters = (unsigned*)s_geometry.mapped + table;
    NSMutableArray* geometries = [NSMutableArray arrayWithCapacity:n];
    unsigned generation = s_merged.generation + 1;
    unsigned g = 0;
    for(unsigned i = 0; i < s_instanceCount; i++)
    {
        Instance& in = s_instances[i];
        const Blas& b = s_blas[in.id];
        if(!(in.world && b.live && b.input && b.inputTriangles))
            continue;
        // Metal's matrix is 4 columns of 3, the instance's 3 rows of 4
        for(int c = 0; c < 4; c++)
            for(int r = 0; r < 3; r++)
                matrices[g].columns[c].elements[r] = in.transform[r * 4 + c];
        casters[g] = in.id;
        MTLAccelerationStructureTriangleGeometryDescriptor* geometry = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geometry.vertexBuffer = (id<MTLBuffer>)b.input;
        geometry.vertexStride = 12;
        geometry.vertexFormat = MTLAttributeFormatFloat3;
        geometry.indexBuffer = (id<MTLBuffer>)b.input;
        geometry.indexBufferOffset = (size_t)b.inputVertices * 12;
        geometry.indexType = MTLIndexTypeUInt32;
        geometry.triangleCount = b.inputTriangles;
        geometry.opaque = !b.alpha;
        geometry.transformationMatrixBuffer = transforms;
        geometry.transformationMatrixBufferOffset = (size_t)g * sizeof(MTLPackedFloat4x3);
        [geometries addObject:geometry];
        in.merged = generation;
        g++;
    }
    MTLPrimitiveAccelerationStructureDescriptor* d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = geometries;
    d.usage = MTLAccelerationStructureUsageNone;
    MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:d];
    id<MTLBuffer> scratch = [device newBufferWithLength:sizes.buildScratchBufferSize ? sizes.buildScratchBufferSize : 16
                                                options:MTLResourceStorageModePrivate];
    id<MTLAccelerationStructure> as = scratch ? NewStructure(sizes.accelerationStructureSize) : nil;
    if(!as)
    {
        // (the instances marked: none matches the generation in use, they stay on their own)
        GeometryFree(table, n);
        return;
    }
    g_pmtl->RetireObject(s_merged.as);
    if(s_merged.oldTableWords)
        GeometryFree(s_merged.oldTable, s_merged.oldTableWords);
    s_merged.oldTable = s_merged.table;
    s_merged.oldTableWords = s_merged.tableWords;
    s_merged.as = pmtlKeep(as);
    s_merged.address = StructureId(as);
    s_merged.table = table;
    s_merged.tableWords = n;
    s_merged.count = n;
    s_merged.generation = generation;
    s_merged.frame = s_frame;
    QueueBuild(d, as, nil, scratch);
    s_buildsThisFrame++;
    if(s_log)
        fprintf(stderr, "PDDI sun: the world merged: %u instances, %.1f MB\n", n,
                (double)sizes.accelerationStructureSize / (1024.0 * 1024.0));
}

// (an empty one that is empty already is left as it is: off, low and the front end build nothing)
static void BuildTlas(id<MTLAccelerationStructureCommandEncoder> encoder, Tlas& t, unsigned count)
{
    if(count == 0 && t.built == 1)
        return;
    t.built = count + 1;
    memcpy(t.count.mapped, &count, sizeof(count));
    [encoder buildAccelerationStructure:t.as
                             descriptor:(__bridge MTLIndirectInstanceAccelerationStructureDescriptor*)t.descriptor
                          scratchBuffer:t.scratch.buffer scratchBufferOffset:0];
}

void pmtlSunEndFrame()
{
    if(!pmtlSunReady())
        return;
    // prim buffers gone: their instances out, their structures retired, their ids free again
    pthread_mutex_lock(&s_deadLock);
    unsigned deadCount = s_deadCount;
    unsigned* dead = NULL;
    if(deadCount)
    {
        dead = (unsigned*)malloc(deadCount * sizeof(unsigned));
        memcpy(dead, s_dead, deadCount * sizeof(unsigned));
        s_deadCount = 0;
    }
    pthread_mutex_unlock(&s_deadLock);
    for(unsigned i = 0; i < deadCount; i++)
    {
        if(dead[i] > s_blasCount)
            continue;
        ReleaseBlas(s_blas[dead[i]]);
        s_blas[dead[i]].live = false;
    }

    int mode = Mode();
    if(mode && mode != s_casterMode)
    {
        // low <-> high: the casters made again as meshes or structures, the map from scratch
        for(unsigned i = 1; i <= s_blasCount; i++)
        {
            ReleaseBlas(s_blas[i]);
            s_blas[i].live = false;
            s_blas[i].builds = 0;   // (made again, not rebuilt: else the world's casters count as animated)
        }
        s_instanceCount = 0;
        RebuildHash();
        memset(s_map, 0, sizeof(s_map));
        s_dirtyTiles = 0;
        s_casterMode = mode;
        s_version++;
    }
    bool low = mode == 1;
    id<MTLAccelerationStructure> scene = pmtlSunScene();       // none without ray queries
    unsigned now = SDL_GetTicks();
    bool on = mode > 0 && pmtlSunPrepare();
    bool baking = on && Baking() && (low ? RasterReady() : scene && BakeReady());
    if(baking && !s_map[0].placed)
        MapReset();
    bool bake = baking && BakeWork();
    unsigned kept = 0, used = 0, worldUsed = 0, current = 0, lowWorld = 0, mergedSeen = 0, unmerged = 0;
    Scene* sc = scene ? &s_scenes[g_pmtl->FrameSerial() % pmtlFrames] : NULL;
    // low: the scenes stay empty (the programs with ray queries still bind them)
    SunInstance* out = sc && !low ? (SunInstance*)sc->draws.instances.mapped : NULL;
    SunInstance* worldOut = baking && out ? (SunInstance*)sc->world.instances.mapped : NULL;
    for(unsigned i = 0; i < s_instanceCount; i++)
    {
        Instance& in = s_instances[i];
        Blas& b = s_blas[in.id];
        bool thisFrame = in.lastFrame == s_frame;
        bool alive = on && b.live && (low ? b.mesh.buffer != nil : b.as && b.address);
        if(!baking)
        {
            in.world = false;
            if(!alive || low || !(thisFrame || (in.keep && in.streak >= 3 && now - in.lastMs < kKeepMs)))
                continue;
            s_instances[kept++] = in;
            if(out && used < (unsigned)kMaxInstances)
            {
                FillInstance(out[used++], in);
                current += thisFrame;
            }
            continue;
        }
        if(!alive)
            continue;
        // the static world goes in the map (not things rebuilt often: animated; not things only paused a moment)
        if(!in.world && in.keep && thisFrame && in.streak >= (low ? kLowWorldStreak : kWorldStreak) &&
           b.builds <= 3)
        {
            in.world = true;
            in.builds = b.builds;
            in.ticket = MarkDirty(in);
        }
        else if(in.world && b.builds != in.builds)
        {
            in.world = b.builds <= 3;
            in.builds = b.builds;
            in.ticket = MarkDirty(in);
        }
        if(in.world && !thisFrame)
            in.missing = InView(in) ? in.missing + 1 : 0;
        if(!thisFrame && !(in.world && now - in.lastMs < kWorldKeepMs && in.missing < kMissingFrames))
        {
            if(in.world && in.missing >= kMissingFrames)
                MarkDirty(in);      // gone from where it stood: its shadow too
            continue;
        }
        s_instances[kept++] = in;
        if(out && thisFrame && (!in.world || in.ticket > s_bakedTicket) && used < (unsigned)kMaxInstances)
        {
            FillInstance(out[used++], in);
            current++;
        }
        if(in.world && worldOut && s_merged.as && in.merged == s_merged.generation)
            mergedSeen++;       // in the merged structure
        else if(in.world && worldOut && worldUsed < (unsigned)kMaxInstances - 1)
        {
            FillInstance(worldOut[worldUsed++], in);
            unmerged += b.input != nil;
        }
        else if(in.world && low)
            lowWorld++;         // (the log's; the world's scene stays empty)
    }
    s_instanceCount = kept;
    RebuildHash();
    if(worldOut)
    {
        if(s_merged.as)
        {
            SunInstance local;
            memset(&local, 0, sizeof(local));
            for(int c = 0; c < 3; c++)
                local.transformationMatrix.columns[c].elements[c] = 1.0f;
            local.options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling;   // opaque by geometry
            local.mask = 0x01;
            local.userID = kMergedId | s_merged.table;
            local.accelerationStructureID._impl = s_merged.address;
            memcpy(&worldOut[worldUsed++], &local, sizeof(local));
        }
        // made again when one of its instances is gone (at once: its shadow stays till then), or with those that
        // came since
        bool stale = s_merged.as && mergedSeen != s_merged.count;
        if(stale ? s_frame - s_merged.frame >= 2 : unmerged && s_frame - s_merged.frame >= kMergeFrames)
            MergeWorld();
    }
    else if(s_merged.as)
        DropMerged();
    for(unsigned i = 0; i < deadCount; i++)
    {
        if(dead[i] > s_blasCount)
            continue;
        memset(&s_blas[dead[i]], 0, sizeof(Blas));
        if(s_freeCount == s_freeCapacity)
        {
            s_freeCapacity = s_freeCapacity * 2 + 1024;
            s_freeIds = (unsigned*)realloc(s_freeIds, s_freeCapacity * sizeof(unsigned));
        }
        s_freeIds[s_freeCount++] = dead[i];
    }
    free(dead);

    // the sun: the sky's, else the frame's strongest directional light
    if(!s_fixedDirection && (s_sky || s_bestLight > 0.0f))
    {
        if(s_sky)
            memcpy(s_bestDirection, s_skyDirection, sizeof(s_bestDirection));
        Elevate(s_bestDirection);
        float d = fabsf(s_bestDirection[0] - s_direction[0]) + fabsf(s_bestDirection[1] - s_direction[1]) +
                  fabsf(s_bestDirection[2] - s_direction[2]);
        if(d > 1e-4f)
        {
            memcpy(s_direction, s_bestDirection, sizeof(s_direction));
            s_version++;
            if(s_log)
            {
                float sun[3], shade[3];
                pmtlSunColours(sun, shade);
                fprintf(stderr, "PDDI sun: %.1f degrees up, light %.2f %.2f %.2f, shade %.2f %.2f %.2f\n",
                        asinf(s_direction[1]) * 180.0f / 3.14159265f, sun[0], sun[1], sun[2], shade[0], shade[1],
                        shade[2]);
            }
            if(baking)
            {
                MapReset();
                bake = false;   // the world's instances were filled for the old map: next frame
            }
        }
    }
    s_bestLight = 0.0f;

    CoverRead((unsigned)(g_pmtl->FrameSerial() % pmtlFrames));
    if(!SkyOn())
        s_coverKnownCount = 0;
    if(sc)
    {
        pmtlBufferRef buffers[4];
        bool made = pmtlSunBuffers(buffers);
        bool sky = baking && !low && sc->world.as && SkyReady() && made;
        bool rays = bake && !low && made;
        if(sky && !s_skyCleared)
        {
            // no cell held yet (before the encoders below: the upload blit is one of its own)
            [g_pmtl->UploadBlit() fillBuffer:s_mapBuffer.buffer range:NSMakeRange(kMapBytes, (size_t)kSkyCount * 8) value:0];
            s_skyCleared = true;
        }
        id<MTLCommandBuffer> cmd = g_pmtl->UploadCmd();
        // the bottom levels made this frame, then the top levels that read them
        bool empty = !s_buildCount && !used && sc->draws.built == 1 && (!sc->world.as || (!worldUsed && sc->world.built == 1));
        if(!empty)
        {
            id<MTLAccelerationStructureCommandEncoder> build = [cmd accelerationStructureCommandEncoder];
            if(s_heapCount)
                [build useHeaps:(const id<MTLHeap>*)s_heaps count:s_heapCount];
            EncodeBuilds(build);
            BuildTlas(build, sc->draws, used);
            // the world's every frame (the draws trace it where the map cannot draw an edge; empty when not baking)
            if(sc->world.as)
                BuildTlas(build, sc->world, worldUsed);
            [build endEncoding];
        }
        if(rays || sky)
        {
            id<MTLComputeCommandEncoder> compute = [cmd computeCommandEncoder];
            if(s_heapCount)
                [compute useHeaps:(const id<MTLHeap>*)s_heaps count:s_heapCount];
            if(rays)
            {
                BindBake(compute, sc->world.as, buffers, s_bakePipeline);
                Bake(cmd, compute);
            }
            if(sky)
                SkyBake(compute, sc->world.as, buffers);
            [compute endEncoding];
            if(sky)
                CoverCopy(g_pmtl->UploadBlit(), (unsigned)(g_pmtl->FrameSerial() % pmtlFrames));
        }
    }
    if(bake && low)
        Bake(g_pmtl->UploadCmd(), nil);
    if((s_frame & 1023) == 0)
        TrimHeaps();
    // where the next frames' map is (after this frame's bake: its draws were recorded with the windows before)
    if(baking)
        MapPlace();

    if(s_log)
    {
        static unsigned s_lastLog = 0;
        static unsigned s_builds = 0;
        s_builds += s_buildsThisFrame;
        if(now - s_lastLog > 5000)
        {
            fprintf(stderr, "PDDI sun: %s, direction %.2f %.2f %.2f, %u instances drawn (%u this frame), %u baked, "
                    "%u structures, %u built, %u draws not in the view, %u texels baked (%u casters drawn)\n", on ? "on" : "off",
                    s_direction[0], s_direction[1], s_direction[2], used, current, worldUsed + lowWorld + mergedSeen,
                    s_blasCount - s_freeCount, s_builds, s_notInView, s_bakedTexels, s_rasterDraws);
            s_notInView = 0;
            s_lastLog = now;
            s_builds = 0;
            s_bakedTexels = 0;
            s_rasterDraws = 0;
        }
    }
    s_buildsThisFrame = 0;
    s_coverAskCount = 0;
    s_frame++;
}

void pmtlSunShutdown()
{
    if(!g_pmtl || !g_pmtl->Device())
        return;
    EncodeBuilds(nil);
    free(s_builds);
    s_builds = NULL;
    s_buildCapacity = 0;
    for(unsigned i = 1; i <= s_blasCount; i++)
    {
        FreeSkin(s_blas[i], true);
        pmtlDrop(s_blas[i].as);
        pmtlDrop(s_blas[i].input);
        g_pmtl->DestroyNow(s_blas[i].mesh);
    }
    pmtlDrop(s_merged.as);
    memset(&s_merged, 0, sizeof(s_merged));
    for(int i = 0; i < s_heapCount; i++)
        pmtlDrop(s_heaps[i]);
    s_heapCount = 0;
    g_pmtl->DestroyNow(s_casterTable);
    g_pmtl->DestroyNow(s_masks);
    g_pmtl->DestroyNow(s_geometry);
    free(s_geometryFree);
    s_geometryFree = NULL;
    s_geometryFreeCount = s_geometryFreeCapacity = 0;
    memset(s_maskOwner, 0, sizeof(s_maskOwner));
    free(s_blas);
    s_blas = NULL;
    s_blasCount = s_blasCapacity = 0;
    s_freeCount = 0;
    for(int f = 0; f < pmtlFrames; f++)
    {
        DestroyTlas(s_scenes[f].draws);
        DestroyTlas(s_scenes[f].world);
    }
    s_scenesMade = false;
    g_pmtl->DestroyNow(s_mapBuffer);
    for(int f = 0; f < pmtlFrames; f++)
    {
        g_pmtl->DestroyNow(s_coverReadback[f]);
        s_coverAskedCount[f] = 0;
    }
    s_coverKnownCount = 0;
    pmtlDrop(s_bakePipeline);
    pmtlDrop(s_skyPipeline);
    s_skyPipeline = nil;
    s_skyFailed = false;
    s_skyCleared = false;
    s_bakePipeline = nil;
    s_bakeFailed = false;
    DestroyRaster();
    s_casterMode = 0;
    memset(s_map, 0, sizeof(s_map));
    s_dirtyTiles = 0;
    s_instanceCount = 0;
    s_hashSize = 0;
    free(s_hash);
    s_hash = NULL;
}

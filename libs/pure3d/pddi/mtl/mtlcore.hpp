// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer core (pddi/mtl): device, frames, render targets, the layer, presenting.
//=============================================================================

// The Metal pddi mirrors the Vulkan one (pddi/vk) file by file: the same pddi classes, the same GLSL (glshaders.cpp
// with PVK defined, compiled to SPIR-V by libshar_glslang and from there to Metal Shading Language by SPIRV-Cross in
// the same library, shar_glslang.h), the same D3D8 parity rules. Notes: port/notes/metal.md.
//
// Frames: as the Vulkan core's. The game draws into offscreen targets (colour + depth/stencil, multisampled ones too
// with anti-aliasing) that keep their contents between frames. Present draws the scene colour into the layer's
// drawable through the gamma pass. pmtlFrames frames are in flight; each has a command buffer for uploads (committed
// first) and one for drawing, and a transient ring (streamed vertices, uniforms, staging). GPU objects freed by the
// game (any thread) are released once the frames that might use them have finished.
//
// Pure3D creates textures and prim buffers on its loader threads: as in the other pddis they keep a CPU copy and are
// uploaded on the render thread when first drawn. Only Retire is called from other threads.
//
// Objective-C++: the renderer's sources are .mm files compiled with ARC, but its structs and classes are plain data
// as the Vulkan ones are (memset, copied, kept in arrays), so the Metal objects in them are unretained references
// that are owned by hand: pmtlKeep when one is stored, Retire or pmtlDrop when it goes. ARC manages locals only.
// The headers also compile as plain C++ (the references are void* there); functions that take or return a Metal
// object are declared for Objective-C++ only.
//
// Conventions against Vulkan's (what the mirrored code has to change):
// - Clip space: z 0..1 as Vulkan (the PVK shader path), but y points up as in GL. The Vulkan renderer draws the game
//   with a negative viewport height to get GL's picture; here that is the plain viewport: RenderState's viewport and
//   scissor (x, y from the top, width, height) go to Metal as they are. Where the Vulkan code flips with a positive
//   height (post passes) the vertex function is built with shar_msl_options.flipVertexY: Metal has no negative
//   viewport.
// - Framebuffer and texture coordinates start at the top left, as Vulkan's: gl_FragCoord, texel rows and readbacks
//   need nothing.
// - Winding is judged on screen as in Vulkan and GL: the Vulkan renderer's counter-clockwise front face stays.
// - Depth/stencil is Depth32Float_Stencil8 (Apple GPUs have no 24-bit one); the colour target RGBA8Unorm.
// - There are no image layouts or barriers, no render-pass clear command (pmtlCore::Clear), no pipeline layout or
//   descriptor sets (argument table indices: shar_glslang.h), and encoder state does not survive the encoder
//   (EncoderGeneration).

#ifndef _MTLCORE_HPP_
#define _MTLCORE_HPP_

#include <pthread.h>
#include <stddef.h>
#include <SDL2/SDL.h>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

// references for fields and arrays (never for a local that receives a new object: that is released at once; the
// build makes it an error)
typedef __unsafe_unretained id<MTLBuffer> pmtlBufferRef;
typedef __unsafe_unretained id<MTLTexture> pmtlTextureRef;
typedef __unsafe_unretained id<MTLSamplerState> pmtlSamplerRef;
typedef __unsafe_unretained id<MTLRenderPipelineState> pmtlRenderPipelineRef;
typedef __unsafe_unretained id<MTLComputePipelineState> pmtlComputePipelineRef;
typedef __unsafe_unretained id<MTLDepthStencilState> pmtlDepthStencilRef;
typedef __unsafe_unretained id<MTLFunction> pmtlFunctionRef;
typedef __unsafe_unretained id<MTLAccelerationStructure> pmtlAccelRef;
typedef __unsafe_unretained id pmtlObjectRef;

// the reference a field holds: one retain, taken here and given back by pmtlDrop or pmtlCore::Retire
static inline id pmtlKeep(id object)
{
    if(object)
        CFRetain((__bridge CFTypeRef)object);
    return object;
}

static inline void pmtlDrop(id object)
{
    if(object)
        CFRelease((__bridge CFTypeRef)object);
}
#else
typedef void* pmtlBufferRef;
typedef void* pmtlTextureRef;
typedef void* pmtlSamplerRef;
typedef void* pmtlRenderPipelineRef;
typedef void* pmtlComputePipelineRef;
typedef void* pmtlDepthStencilRef;
typedef void* pmtlFunctionRef;
typedef void* pmtlAccelRef;
typedef void* pmtlObjectRef;
#endif

const int pmtlFrames = 2;

// MTLPixelFormat values (the headers compile without Metal's)
enum
{
    PMTL_FORMAT_RGBA8 = 70,         // MTLPixelFormatRGBA8Unorm: the colour targets, pass images
    PMTL_FORMAT_BGRA8 = 80,         // MTLPixelFormatBGRA8Unorm: the game's textures (0xAARRGGBB words), the layer's drawables
    PMTL_FORMAT_RGBA32F = 125,      // MTLPixelFormatRGBA32Float: the sun's split target (positions: half floats are
                                    // too coarse, rays started under the ground)
    PMTL_FORMAT_R32F = 55,          // MTLPixelFormatR32Float
    PMTL_FORMAT_DEPTH = 260         // MTLPixelFormatDepth32Float_Stencil8: the depth/stencil targets
};

// MTLTextureUsage bits
enum { PMTL_USAGE_SAMPLED = 1, PMTL_USAGE_STORAGE = 2, PMTL_USAGE_TARGET = 4 };

// buffer argument indices (both stages; shar_glslang.h): the program's uniform block, then whatever the SPIR-V
// binds at 1.., push constants, and the vertex attributes' buffers, one per attribute
enum { PMTL_BUFFER_BLOCK = 0, PMTL_BUFFER_PUSH = 14, PMTL_BUFFER_VERTEX = 16 };

struct pmtlBuffer
{
    pmtlBufferRef buffer;
    unsigned char* mapped;      // host-visible (shared) buffers: their contents
    size_t size;
};

struct pmtlImage
{
    pmtlTextureRef texture;
    unsigned format;            // MTLPixelFormat
    int width, height, mips;
    int samples;
};

// where draws go: colour + depth/stencil, single or multisampled
struct pmtlTarget
{
    pmtlImage colour;
    pmtlImage depth;
    // the multisampled target while the sun's rays are traced apart (SunSplit): what full sun adds to colour, and
    // each receiver's position from the camera + its kind (mtlpipeline.mm SunMask)
    pmtlImage sun, geo;
};

class pmtlCore
{
public:
    pmtlCore();

    // everything up to the layer; false (with the reason on stderr) when Metal cannot draw into this window
    bool Init(SDL_Window* window);
    void Shutdown();

    bool bcTextures;            // BC1-3 (DXT) textures
    bool anisotropy;            // always
    bool pointPolygons;         // never: Metal fills or outlines triangles (point fill draws solid, as MoltenVK)
    unsigned depthFormat;       // PMTL_FORMAT_DEPTH
    int maxSamples;             // the most the device has for the targets' formats (1, 2, 4 or 8)
    int maxTextureSize;
    int uniformAlignment;       // for the offset of a uniform block in a buffer
    bool rayQuery;              // ray tracing (intersection queries in fragment and compute functions); the sun
    bool quadFragment;          // quad operations in fragment functions (the sun's shared probe rays)
    char deviceName[128];

    // buffers and textures. Host-visible buffers are shared storage (mapped), the others private. Images are
    // private: filled through UploadBlit from a transient or staging buffer, or drawn into.
    bool CreateBuffer(size_t size, bool hostVisible, pmtlBuffer* out);
    bool CreateImage(int width, int height, int mips, unsigned format, int samples, unsigned usage, pmtlImage* out);
    void DestroyNow(pmtlBuffer& b);
    void DestroyNow(pmtlImage& i);

    // released once the GPU is past the frame being recorded (any thread); the struct is cleared
    void Retire(pmtlBuffer& b);
    void Retire(pmtlImage& i);

    // space for this frame only, host-visible: vertices, uniforms, staging. NULL when out of memory.
    void* Transient(size_t size, size_t align, pmtlBufferRef* buffer, size_t* offset);
    unsigned long long FrameSerial() const { return serial; }

    // draw targets: the frame's (multisampled when anti-aliasing is on), resized with the window
    void SetSize(int width, int height);
    void SetSamples(int samples);       // 1 = off; clamped to what the device has
    void ReportSamples();               // logs the targets' samples when that changed
    int Samples() const { return targetSamples; }
    int Width() const { return scene.colour.texture ? scene.colour.width : width; }     // of the targets as made
    int Height() const { return scene.colour.texture ? scene.colour.height : height; }
    pmtlTarget& Target() { return msActive ? msTarget : scene; }
    // anti-aliasing asked for but the targets single-sampled for the sun's rays (mtlpost.mm: fxaa instead)
    bool SamplesHeldBack() const { return sunSingleSample && requestedSamples > 1; }
    // Shadows High with anti-aliasing: the materials do not trace (a function with ray tracing code is run for every
    // sample), they draw the shaded colour, what full sun would add and where they are into three targets, and when
    // the multisampled target is resolved one pass traces once a pixel and adds the sun (the split pass).
    bool SunSplit() const { return sunSplit; }                  // the targets are made for it
    bool SplitActive() const { return splitActive && msActive; } // the pass now open has the two extra targets
    void NoteSplitDraw() { splitDrawn = true; }
    pmtlImage& SplitSun() { return msTarget.sun; }
    pmtlImage& SplitGeo() { return msTarget.geo; }
    void SetSplitPass(void (*pass)(void*, void*), void* arg) { splitPass = pass; splitPassArg = arg; }
    int ActiveSamples() const { return msActive ? targetSamples : 1; }  // of Target(): pipeline states are made for it
    pmtlTarget& Scene() { return scene; }       // the single-sampled one (what is presented)
    // for post passes (shar_depth_samples): the multisampled depth buffer, kept after the resolve, and its samples per
    // pixel (0: anti-aliasing off)
    pmtlImage& MultisampledDepth() { return msTarget.depth; }
    int DepthSamples() const { return targetSamples > 1 ? targetSamples : 0; }

    // a render pass into the current target, contents kept. EndRendering before anything else is encoded on the
    // frame's command buffer (a pass into another texture, a blit, a compute pass) and after it.
    void BeginRendering();
    void EndRendering();
    bool Rendering() const { return rendering; }
    // changes whenever what a caller set on Encoder() is gone: a new encoder, or the core drew with its own state
    // (Clear). Whoever caches encoder state compares it before every draw.
    unsigned EncoderGeneration() const { return encoderGeneration; }
    void ResolveTarget();                       // multisampled -> scene (colour, depth, stencil); then draws go to scene

    // as vkCmdClearAttachments in the Vulkan renderer: colour and/or depth and/or stencil of the current target
    // within a rectangle (x, y from the top; NULL: all of it), write masks not applied. Before the frame's first
    // draw a whole-target clear costs nothing (the pass starts cleared); otherwise it is drawn.
    void Clear(bool clearColour, const float* rgba, bool clearDepth, float depth, bool clearStencil, unsigned stencil,
               const int* rect);

    // submits the frame and presents the scene colour through the gamma pass; starts the next frame. Not to be
    // called inside an @autoreleasepool block: the frame's own pool is replaced here.
    void Present(float gamma, SDL_Window* window);
    void BeginFrame();
    void WaitIdle();

    // SHAR_SHOT_EVERY and pddiDisplay::Screenshot: the scene colour, read back at the next Present (RGBA, top row
    // first); delivered to the callback when the frame completes
    void RequestReadback(void (*done)(const unsigned char* rgba, int width, int height));

#ifdef __OBJC__
    id<MTLDevice> Device() const { return device; }
    id<MTLCommandQueue> Queue() const { return queue; }

    // the frame being recorded (render thread). One encoder at a time on it: Encoder() is the core's render pass
    // into Target(), begun when needed; valid until the next call that may end it (EndRendering, ResolveTarget,
    // Present, another module's drawing), so fetch it for every draw.
    id<MTLCommandBuffer> Cmd();
    id<MTLRenderCommandEncoder> Encoder();
    // work that runs before the frame's draws (its results are visible to all of them), on a command buffer of its
    // own: texture and buffer uploads go through UploadBlit, an encoder kept open for the frame; UploadCmd ends it
    // for a caller that needs another kind of encoder (which it ends itself before returning)
    id<MTLBlitCommandEncoder> UploadBlit();
    id<MTLCommandBuffer> UploadCmd();

    // any Metal object a field kept (pipeline and depth/stencil states, samplers, functions, acceleration
    // structures): released once the GPU is past the frame being recorded (any thread)
    void RetireObject(id object);

    // GLSL made SPIR-V by shar_glslang -> a Metal function (stage 0 vertex, 1 fragment, 2 compute; options may be
    // NULL). nil on failure (log printed, the source too with SHAR_MTL_DEBUG=1). Not kept: pmtlKeep it for a field.
    // resources (may be NULL): the function's bindings, to be freed with shar_msl_free.
    id<MTLFunction> NewFunction(const char* name, const unsigned* words, size_t count, int stage,
                                const struct shar_msl_options* options, struct shar_msl_shader* reflection);
    // Metal Shading Language written by hand (the core's own passes)
    id<MTLFunction> NewFunctionFromSource(const char* name, const char* source, const char* entry);
#endif

private:
    struct Frame
    {
        unsigned long long serial;
        // transient ring: chunks of host-visible memory, reused each time the frame comes round
        struct Chunk { pmtlBuffer buffer; size_t used; } chunks[16];
        int chunkCount;
        pmtlBuffer readback;
        void (*readbackDone)(const unsigned char*, int, int);
        int readbackWidth, readbackHeight;
    };

    bool CreateTargets();
    void DestroyTargets();
    bool CreatePasses();
    void FlushRetired(unsigned long long completed);
    void WaitFor(unsigned long long frameSerial);
    void DrawClear(bool clearColour, const float* rgba, bool clearDepth, float depth, bool clearStencil,
                   unsigned stencil, const int* rect);

    pmtlObjectRef device;           // id<MTLDevice>
    pmtlObjectRef queue;            // id<MTLCommandQueue>
    pmtlObjectRef layer;            // CAMetalLayer
    void* view;                     // SDL_MetalView
    int layerWidth, layerHeight;

    Frame frames[pmtlFrames];
    int frame;
    unsigned long long serial;      // of the frame being recorded
    unsigned long long completed;   // the last frame the GPU has finished (frameLock)
    pthread_mutex_t frameLock;
    pthread_cond_t frameDone;
    bool frameOpen;
    pmtlObjectRef cmd, upload;      // id<MTLCommandBuffer>
    pmtlObjectRef uploadBlit;       // id<MTLBlitCommandEncoder>
    pmtlObjectRef encoder;          // id<MTLRenderCommandEncoder>
    void* pool;                     // the frame's autorelease pool
    pthread_t poolThread;

    int width, height;              // draw targets' size
    int requestedSamples, targetSamples, reportedSamples;
    pmtlTarget scene, msTarget;
    bool msActive;                  // this frame draws into msTarget (until ResolveTarget)
    bool sunSplit, splitActive, splitDrawn, pendingSplit;
    void (*splitPass)(void* arg, void* encoder);    // (id<MTLRenderCommandEncoder>, into the scene's colour)
    void* splitPassArg;
    bool sunSingleSample;           // ray-traced shadows on: the targets made single-sampled whatever was asked
    bool rendering;
    unsigned encoderGeneration;
    bool targetsDirty;

    // a whole-target clear asked for while no pass was open: the next pass starts with it
    bool pendingColour, pendingDepth, pendingStencil;
    float pendingRgba[4], pendingDepthValue;
    unsigned pendingStencilValue;

    // the present (gamma) pass and the drawn clear
    pmtlRenderPipelineRef presentPipeline;
    pmtlSamplerRef presentSampler;
    pmtlFunctionRef clearVertex, clearFragment;
    pmtlRenderPipelineRef clearPipelines[4][2][2];  // ..., with the sun's split targets or not     // by log2(samples), colour written or not
    pmtlDepthStencilRef clearDepthStencil[2][2];    // by depth written, stencil written

    void (*pendingReadback)(const unsigned char*, int, int);

    // retired objects
    struct Retired
    {
        unsigned long long serial;
        void* object;               // one retain
    };
    Retired* retired;
    int retiredCount, retiredCapacity;
    pthread_mutex_t retireLock;
    void PushRetired(void* object);
};

extern pmtlCore* g_pmtl;    // set while the Metal renderer runs

// the platform layer (linuxplatform_sdl.cpp): starts Metal for an SDL_WINDOW_METAL window; false = use another
// renderer
bool pmtlStart(SDL_Window* window);
bool pmtlActive();

#endif

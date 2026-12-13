// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer core (see mtlcore.hpp)
//=============================================================================

#include <pddi/mtl/mtlcore.hpp>
#include <pddi/mtl/mtlsun.hpp>

#import <CoreGraphics/CoreGraphics.h>
#include <SDL2/SDL_metal.h>
#include <shar_glslang.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

pmtlCore* g_pmtl = NULL;

static const size_t kChunkSize = 8 * 1024 * 1024;      // transient ring chunks

// the header's constants are Metal's
typedef char pmtlCheckRGBA8[PMTL_FORMAT_RGBA8 == MTLPixelFormatRGBA8Unorm ? 1 : -1];
typedef char pmtlCheckBGRA8[PMTL_FORMAT_BGRA8 == MTLPixelFormatBGRA8Unorm ? 1 : -1];
typedef char pmtlCheckR32F[PMTL_FORMAT_R32F == MTLPixelFormatR32Float ? 1 : -1];
typedef char pmtlCheckDepth[PMTL_FORMAT_DEPTH == MTLPixelFormatDepth32Float_Stencil8 ? 1 : -1];
typedef char pmtlCheckUsage[PMTL_USAGE_SAMPLED == MTLTextureUsageShaderRead && PMTL_USAGE_STORAGE == MTLTextureUsageShaderWrite &&
                            PMTL_USAGE_TARGET == MTLTextureUsageRenderTarget ? 1 : -1];
typedef char pmtlCheckPush[PMTL_BUFFER_PUSH == SHAR_MSL_PUSH_BUFFER && PMTL_BUFFER_VERTEX == SHAR_MSL_VERTEX_BUFFER ? 1 : -1];

// the frame's autorelease pool spans calls, which @autoreleasepool cannot
extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void* pool);

static int EnvInt(const char* name, int fallback)
{
    const char* e = getenv(name);
    return e ? atoi(e) : fallback;
}

static size_t AlignUp(size_t v, size_t a)
{
    return (v + a - 1) / a * a;
}

pmtlCore::pmtlCore()
{
    memset(this, 0, sizeof(*this));     // plain data and unretained references only
    pthread_mutex_init(&frameLock, NULL);
    pthread_cond_init(&frameDone, NULL);
    pthread_mutex_init(&retireLock, NULL);
    requestedSamples = targetSamples = 1;
    sunSingleSample = false;
    sunSplit = splitActive = splitDrawn = pendingSplit = false;
    splitPass = NULL;
    splitPassArg = NULL;
    reportedSamples = 0;
}

//-----------------------------------------------------------------------------
// Device and layer
//-----------------------------------------------------------------------------

bool pmtlCore::Init(SDL_Window* window)
{
    @autoreleasepool
    {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if(!d)
        {
            fprintf(stderr, "PDDI: no Metal device\n");
            return false;
        }
        device = pmtlKeep(d);
        queue = pmtlKeep([d newCommandQueue]);
        if(!queue)
            return false;

        view = SDL_Metal_CreateView(window);
        CAMetalLayer* l = view ? (__bridge CAMetalLayer*)SDL_Metal_GetLayer(view) : nil;
        if(!l)
        {
            fprintf(stderr, "PDDI: no Metal layer for the window (%s)\n", SDL_GetError());
            return false;
        }
        layer = pmtlKeep(l);
        l.device = d;
        l.pixelFormat = MTLPixelFormatBGRA8Unorm;
        l.framebufferOnly = YES;
        // The drawable has the window's size in points, so on a Retina screen the window server scales it up:
        // nearest, as MoltenVK sets its layer (pixels doubled exactly, the Vulkan renderer's look). The default
        // linear filter is also slow there: presenting cost 1.4 ms of GPU time a frame at 800x600.
        l.magnificationFilter = kCAFilterNearest;
        l.minificationFilter = kCAFilterNearest;
        // the frame's colours are sRGB, as the Vulkan renderer's swapchain says (a wide-gamut screen would
        // oversaturate untagged ones)
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        l.colorspace = srgb;
        CGColorSpaceRelease(srgb);
        // vsync as the other renderers; SHAR_VSYNC=0: presented as soon as drawn
        l.displaySyncEnabled = EnvInt("SHAR_VSYNC", 1) != 0;

        snprintf(deviceName, sizeof(deviceName), "%s", [[d name] UTF8String]);
        bcTextures = [d supportsBCTextureCompression] && !getenv("SHAR_GL_NO_S3TC");
        anisotropy = true;
        pointPolygons = false;
        depthFormat = PMTL_FORMAT_DEPTH;
        maxSamples = 1;
        for(int s = 8; s > 1 && maxSamples == 1; s >>= 1)
            if([d supportsTextureSampleCount:s])
                maxSamples = s;
        bool apple = [d supportsFamily:MTLGPUFamilyApple1];
        maxTextureSize = apple || [d supportsFamily:MTLGPUFamilyMac2] ? 16384 : 8192;
        uniformAlignment = apple ? 16 : 256;
        rayQuery = pmtlSunWantRays() && [d supportsRaytracing] && [d supportsRaytracingFromRender];
        quadFragment = rayQuery && EnvInt("SHAR_SUN_QUAD", 1) != 0;

        int w = 0, h = 0;
        SDL_Metal_GetDrawableSize(window, &w, &h);
        width = w > 0 ? w : 640;
        height = h > 0 ? h : 480;
        if(!CreatePasses())
            return false;
        targetsDirty = true;
        fprintf(stderr, "PDDI: Metal, %s%s\n", deviceName, rayQuery ? " (ray tracing)" : "");
        // what the sun can be here, as the Vulkan renderer reports it
        if(pmtlSunWanted() && !rayQuery)
            fprintf(stderr, "PDDI: %s: no ray queries: low sun shadows only\n", deviceName);
    }
    pool = objc_autoreleasePoolPush();
    poolThread = pthread_self();
    return true;
}

void pmtlCore::WaitFor(unsigned long long frameSerial)
{
    pthread_mutex_lock(&frameLock);
    while(completed < frameSerial)
        pthread_cond_wait(&frameDone, &frameLock);
    pthread_mutex_unlock(&frameLock);
}

// every committed frame: the one being recorded is not waited for
void pmtlCore::WaitIdle()
{
    WaitFor(frameOpen ? serial - 1 : serial);
}

void pmtlCore::Shutdown()
{
    if(device)
    {
        if(frameOpen)
        {
            // the frame being recorded is dropped
            if(encoder)
                [(id<MTLRenderCommandEncoder>)encoder endEncoding];
            if(uploadBlit)
                [(id<MTLBlitCommandEncoder>)uploadBlit endEncoding];
            pmtlDrop(encoder);
            pmtlDrop(uploadBlit);
            pmtlDrop(cmd);
            pmtlDrop(upload);
            encoder = uploadBlit = cmd = upload = nil;
            frameOpen = false;
            serial--;
        }
        WaitIdle();
        pmtlSunShutdown();
        DestroyTargets();
        FlushRetired(~0ull);
        for(int f = 0; f < pmtlFrames; f++)
        {
            Frame& fr = frames[f];
            for(int c = 0; c < fr.chunkCount; c++)
                DestroyNow(fr.chunks[c].buffer);
            DestroyNow(fr.readback);
            fr.chunkCount = 0;
        }
        pmtlDrop(presentPipeline);
        pmtlDrop(presentSampler);
        pmtlDrop(clearVertex);
        pmtlDrop(clearFragment);
        for(int s = 0; s < 4; s++)
            for(int c = 0; c < 2; c++)
                for(int x = 0; x < 2; x++)
                    pmtlDrop(clearPipelines[s][c][x]);
        for(int z = 0; z < 2; z++)
            for(int s = 0; s < 2; s++)
                pmtlDrop(clearDepthStencil[z][s]);
        presentPipeline = nil;
        presentSampler = nil;
        clearVertex = clearFragment = nil;
        memset(clearPipelines, 0, sizeof(clearPipelines));
        memset(clearDepthStencil, 0, sizeof(clearDepthStencil));
    }
    pmtlDrop(layer);
    pmtlDrop(queue);
    pmtlDrop(device);
    layer = queue = device = nil;
    if(view)
        SDL_Metal_DestroyView(view);
    view = NULL;
    if(pool && pthread_equal(poolThread, pthread_self()))
        objc_autoreleasePoolPop(pool);
    pool = NULL;
    free(retired);
    retired = NULL;
    retiredCount = retiredCapacity = 0;
}

//-----------------------------------------------------------------------------
// Functions
//-----------------------------------------------------------------------------

// SHAR_MTL_DUMP=<folder>: every function's Metal Shading Language as <name>.<stage>.metal (an existing folder)
static void DumpSource(const char* name, int stage, const char* source)
{
    const char* folder = getenv("SHAR_MTL_DUMP");
    if(!folder || !folder[0])
        return;
    static const char* const kStages[4] = { "vert", "frag", "comp", "points.vert" };
    char file[512];
    int n = snprintf(file, sizeof(file), "%s/", folder);
    for(const char* c = name ? name : "shader"; *c && n < (int)sizeof(file) - 16; c++)
        file[n++] = (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9') ? *c : '_';
    snprintf(file + n, sizeof(file) - n, ".%s.metal", kStages[stage < 0 || stage > 3 ? 0 : stage]);
    if(FILE* f = fopen(file, "w"))
    {
        fputs(source, f);
        fclose(f);
    }
}

static id<MTLFunction> Compile(id<MTLDevice> device, const char* name, const char* source, const char* entry, int version)
{
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)(((version / 100) << 16) | (version % 100));
    options.preserveInvariance = YES;       // [[position, invariant]] (shar_msl_options.invariantPosition)
    // fast math as MoltenVK compiles the same shaders; SHAR_MTL_FAST_MATH=0: IEEE rules (to rule it out)
    if(EnvInt("SHAR_MTL_FAST_MATH", 1) == 0)
    {
        if(@available(macOS 15.0, *))
            options.mathMode = MTLMathModeSafe;
        else
            options.fastMathEnabled = NO;
    }
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
    if(!library)
    {
        fprintf(stderr, "PDDI: %s: Metal does not compile it:\n%s\n", name ? name : "shader",
                error ? [[error localizedDescription] UTF8String] : "");
        if(EnvInt("SHAR_MTL_DEBUG", 0))
            fprintf(stderr, "%s\n", source);
        return nil;
    }
    id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:entry]];
    if(!function)
        fprintf(stderr, "PDDI: %s: no function %s in the Metal library\n", name ? name : "shader", entry);
    return function;
}

id<MTLFunction> pmtlCore::NewFunctionFromSource(const char* name, const char* source, const char* entry)
{
    return Compile(Device(), name, source, entry, SHAR_MSL_DEFAULT_VERSION);
}

id<MTLFunction> pmtlCore::NewFunction(const char* name, const unsigned* words, size_t count, int stage,
                                      const shar_msl_options* options, shar_msl_shader* reflection)
{
    shar_msl_shader local;
    shar_msl_shader* shader = reflection ? reflection : &local;
    if(!shar_msl_compile(words, count, stage, options, shader))
    {
        fprintf(stderr, "PDDI: %s: no Metal Shading Language from its SPIR-V: %s\n", name ? name : "shader",
                shader->log ? shader->log : "");
        shar_msl_free(shader);
        return nil;
    }
    DumpSource(name, options && options->pointSize ? 3 : stage, shader->source);
    int version = options && options->mslVersion > 0 ? options->mslVersion : SHAR_MSL_DEFAULT_VERSION;
    id<MTLFunction> function = Compile(Device(), name, shader->source, shader->entry, version);
    if(!reflection || !function)
        shar_msl_free(shader);
    return function;
}

//-----------------------------------------------------------------------------
// Buffers and images
//-----------------------------------------------------------------------------

bool pmtlCore::CreateBuffer(size_t size, bool hostVisible, pmtlBuffer* out)
{
    memset(out, 0, sizeof(*out));
    if(size == 0)
        size = 16;
    id<MTLBuffer> buffer = [Device() newBufferWithLength:size
                                                 options:hostVisible ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
    if(!buffer)
        return false;
    out->buffer = pmtlKeep(buffer);
    out->mapped = hostVisible ? (unsigned char*)[buffer contents] : NULL;
    out->size = size;
    return true;
}

bool pmtlCore::CreateImage(int w, int h, int mips, unsigned format, int samples, unsigned usage, pmtlImage* out)
{
    memset(out, 0, sizeof(*out));
    if(w <= 0 || h <= 0)
        return false;
    MTLTextureDescriptor* d = [MTLTextureDescriptor new];
    d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    d.pixelFormat = (MTLPixelFormat)format;
    d.width = w;
    d.height = h;
    d.mipmapLevelCount = mips > 1 ? mips : 1;
    d.sampleCount = samples > 1 ? samples : 1;
    d.storageMode = MTLStorageModePrivate;
    d.usage = (MTLTextureUsage)usage;
    id<MTLTexture> texture = [Device() newTextureWithDescriptor:d];
    if(!texture)
        return false;
    out->texture = pmtlKeep(texture);
    out->format = format;
    out->width = w;
    out->height = h;
    out->mips = mips > 1 ? mips : 1;
    out->samples = samples > 1 ? samples : 1;
    return true;
}

void pmtlCore::DestroyNow(pmtlBuffer& b)
{
    pmtlDrop(b.buffer);
    memset(&b, 0, sizeof(b));
}

void pmtlCore::DestroyNow(pmtlImage& i)
{
    pmtlDrop(i.texture);
    memset(&i, 0, sizeof(i));
}

// the frame being recorded may still use it, and on another thread the render thread may already be recording the
// next: the next frame's serial covers both
void pmtlCore::PushRetired(void* object)
{
    pthread_mutex_lock(&retireLock);
    if(retiredCount == retiredCapacity)
    {
        retiredCapacity = retiredCapacity * 2 + 64;
        retired = (Retired*)realloc(retired, retiredCapacity * sizeof(Retired));
    }
    retired[retiredCount].serial = serial + 1;
    retired[retiredCount].object = object;
    retiredCount++;
    pthread_mutex_unlock(&retireLock);
}

void pmtlCore::Retire(pmtlBuffer& b)
{
    if(b.buffer)
        PushRetired((__bridge void*)b.buffer);
    memset(&b, 0, sizeof(b));
}

void pmtlCore::Retire(pmtlImage& i)
{
    if(i.texture)
        PushRetired((__bridge void*)i.texture);
    memset(&i, 0, sizeof(i));
}

void pmtlCore::RetireObject(id object)
{
    if(object)
        PushRetired((__bridge void*)object);
}

void pmtlCore::FlushRetired(unsigned long long done)
{
    pthread_mutex_lock(&retireLock);
    int kept = 0;
    for(int i = 0; i < retiredCount; i++)
    {
        Retired& r = retired[i];
        if(r.serial > done)
            retired[kept++] = r;
        else
            CFRelease((CFTypeRef)r.object);
    }
    retiredCount = kept;
    pthread_mutex_unlock(&retireLock);
}

//-----------------------------------------------------------------------------
// Frames
//-----------------------------------------------------------------------------

id<MTLCommandBuffer> pmtlCore::Cmd()
{
    if(!frameOpen)
        BeginFrame();
    return cmd;
}

// made when first asked for, committed before the frame's own: Metal runs command buffers in the order committed
id<MTLCommandBuffer> pmtlCore::UploadCmd()
{
    if(!frameOpen)
        BeginFrame();
    if(uploadBlit)
    {
        [(id<MTLBlitCommandEncoder>)uploadBlit endEncoding];
        pmtlDrop(uploadBlit);
        uploadBlit = nil;
    }
    if(!upload)
        upload = pmtlKeep([Queue() commandBuffer]);
    return upload;
}

id<MTLBlitCommandEncoder> pmtlCore::UploadBlit()
{
    if(!uploadBlit)
        uploadBlit = pmtlKeep([UploadCmd() blitCommandEncoder]);
    return uploadBlit;
}

void* pmtlCore::Transient(size_t size, size_t align, pmtlBufferRef* buffer, size_t* offset)
{
    if(!frameOpen)
        BeginFrame();
    if(align < 1)
        align = 1;
    Frame& fr = frames[frame];
    for(int c = 0; c < fr.chunkCount; c++)
    {
        Frame::Chunk& chunk = fr.chunks[c];
        size_t start = AlignUp(chunk.used, align);
        if(start + size <= chunk.buffer.size)
        {
            chunk.used = start + size;
            *buffer = chunk.buffer.buffer;
            *offset = start;
            return chunk.buffer.mapped + start;
        }
    }
    if(fr.chunkCount == 16)
    {
        // the caller leaves its draw or upload out for this frame (textures retry on their next use)
        static bool s_reported = false;
        if(!s_reported)
            fprintf(stderr, "PDDI: a frame's uploads and uniforms did not fit the transient buffers: parts of it are missing\n");
        s_reported = true;
        return NULL;
    }
    Frame::Chunk& chunk = fr.chunks[fr.chunkCount];
    size_t chunkSize = size > kChunkSize ? AlignUp(size, 1024 * 1024) : kChunkSize;
    if(!CreateBuffer(chunkSize, true, &chunk.buffer))
        return NULL;
    fr.chunkCount++;
    chunk.used = size;
    *buffer = chunk.buffer.buffer;
    *offset = 0;
    return chunk.buffer.mapped;
}

void pmtlCore::BeginFrame()
{
    if(frameOpen)
        return;
    Frame& fr = frames[frame];
    WaitFor(fr.serial);
    if(fr.readbackDone)
    {
        fr.readbackDone(fr.readback.mapped, fr.readbackWidth, fr.readbackHeight);
        fr.readbackDone = NULL;
    }
    FlushRetired(fr.serial);        // the queue runs in order: everything up to this frame is done
    for(int c = 0; c < fr.chunkCount; c++)
        fr.chunks[c].used = 0;
    cmd = pmtlKeep([Queue() commandBuffer]);
    serial++;
    fr.serial = serial;
    frameOpen = true;
    rendering = false;

    // ray-traced shadows: single-sampled targets (see CreateTargets)
    // with anti-aliasing asked for the rays are traced apart instead (SunSplit; SHAR_SUN_SPLIT=0: single-sampled)
    static int s_splitAllowed = -1;
    if(s_splitAllowed < 0)
        s_splitAllowed = EnvInt("SHAR_SUN_SPLIT", 1) != 0;
    // (its position target is 16 bytes a sample: not past 768 MB; 4K at 4x is 531)
    int splitSamples = requestedSamples > maxSamples ? maxSamples : requestedSamples;
    bool split = pmtlSunRays() && requestedSamples > 1 && s_splitAllowed && splitPass &&
                 (size_t)width * height * splitSamples * 16 <= (size_t)768 * 1024 * 1024;
    bool single = pmtlSunRays() && !split;
    if(single != sunSingleSample || split != sunSplit)
    {
        sunSingleSample = single;
        sunSplit = split;
        targetsDirty = true;
    }
    if(targetsDirty)
    {
        DestroyTargets();
        if(!CreateTargets())
            fprintf(stderr, "PDDI: cannot create %dx%d draw targets\n", width, height);
        targetsDirty = false;
    }
    msActive = targetSamples > 1;
    splitActive = pendingSplit = sunSplit && msActive && msTarget.sun.texture && msTarget.geo.texture;
    splitDrawn = false;
}

//-----------------------------------------------------------------------------
// Draw targets
//-----------------------------------------------------------------------------

void pmtlCore::SetSize(int w, int h)
{
    if(w <= 0 || h <= 0 || (w == width && h == height))
        return;
    width = w;
    height = h;
    targetsDirty = true;
}

// what the targets really have, once the settings are read (the display starts at a default) and they are made
void pmtlCore::ReportSamples()
{
    if(targetsDirty || targetSamples == reportedSamples)
        return;
    reportedSamples = targetSamples;
    if(targetSamples < 2 && requestedSamples > 1 && sunSingleSample)
        fprintf(stderr, "PDDI: anti-aliasing off while Shadows is High (ray tracing shades every sample here)\n");
    else if(targetSamples < 2)
        fprintf(stderr, "PDDI: anti-aliasing off\n");
    else if(requestedSamples > targetSamples)
        fprintf(stderr, "PDDI: %dx anti-aliasing (%dx is not available)\n", targetSamples, requestedSamples);
    else
        fprintf(stderr, "PDDI: %dx anti-aliasing\n", targetSamples);
}

void pmtlCore::SetSamples(int samples)
{
    if(samples < 1)
        samples = 1;
    if(samples == requestedSamples && !targetsDirty)
        return;
    requestedSamples = samples;
    targetsDirty = true;
}

// targets are retired, not destroyed: frames in flight may still read them
void pmtlCore::DestroyTargets()
{
    Retire(scene.colour);
    Retire(scene.depth);
    Retire(msTarget.colour);
    Retire(msTarget.depth);
    Retire(msTarget.sun);
    Retire(msTarget.geo);
}

bool pmtlCore::CreateTargets()
{
    pendingColour = pendingDepth = pendingStencil = false;
    const unsigned usage = PMTL_USAGE_TARGET | PMTL_USAGE_SAMPLED;
    if(!CreateImage(width, height, 1, PMTL_FORMAT_RGBA8, 1, usage, &scene.colour) ||
       !CreateImage(width, height, 1, depthFormat, 1, usage, &scene.depth))
        return false;

    // With ray-traced shadows (Shadows High) the scene is drawn single-sampled: an Apple GPU runs a fragment function
    // that traces rays once for every sample, so 4x anti-aliasing cost 4-8 times the frame on an M4 (115 ms against
    // 17 ms at 800x600). The setting is kept and comes back with Low or Off.
    targetSamples = 1;
    int samples = sunSingleSample ? 1 : 8;
    while(samples > 1 && (samples > requestedSamples || samples > maxSamples || ![Device() supportsTextureSampleCount:samples]))
        samples >>= 1;
    if(samples > 1)
    {
        if(CreateImage(width, height, 1, PMTL_FORMAT_RGBA8, samples, PMTL_USAGE_TARGET, &msTarget.colour) &&
           CreateImage(width, height, 1, depthFormat, samples, usage, &msTarget.depth))
        {
            targetSamples = samples;
            if(sunSplit && !(CreateImage(width, height, 1, PMTL_FORMAT_RGBA8, samples, usage, &msTarget.sun) &&
                             CreateImage(width, height, 1, PMTL_FORMAT_RGBA32F, samples, usage, &msTarget.geo)))
            {
                Retire(msTarget.sun);
                Retire(msTarget.geo);
            }
        }
        else
        {
            fprintf(stderr, "PDDI: %dx anti-aliasing unavailable at %dx%d: off\n", samples, width, height);
            Retire(msTarget.colour);
            Retire(msTarget.depth);
        }
    }

    // new targets start black, depth 1, stencil 0: a pass that only clears
    pmtlTarget* targets[2] = { &scene, &msTarget };
    for(int i = 0; i < 2; i++)
    {
        if(!targets[i]->colour.texture)
            continue;
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = targets[i]->colour.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        pass.depthAttachment.texture = targets[i]->depth.texture;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        pass.depthAttachment.clearDepth = 1.0;
        pass.stencilAttachment.texture = targets[i]->depth.texture;
        pass.stencilAttachment.loadAction = MTLLoadActionClear;
        pass.stencilAttachment.storeAction = MTLStoreActionStore;
        pass.stencilAttachment.clearStencil = 0;
        [[(id<MTLCommandBuffer>)cmd renderCommandEncoderWithDescriptor:pass] endEncoding];
    }
    return true;
}

// The multisampled target's store actions are chosen when the pass ends: kept (the frame goes on in another pass:
// movies draw without clearing) or kept and resolved (ResolveTarget).
void pmtlCore::BeginRendering()
{
    if(!frameOpen)
        BeginFrame();
    if(rendering)
        return;
    pmtlTarget& t = Target();
    if(!t.colour.texture)
        return;
    const bool ms = msActive;
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
    pass.colorAttachments[0].texture = t.colour.texture;
    pass.colorAttachments[0].loadAction = pendingColour ? MTLLoadActionClear : MTLLoadActionLoad;
    pass.colorAttachments[0].storeAction = ms ? MTLStoreActionUnknown : MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(pendingRgba[0], pendingRgba[1], pendingRgba[2], pendingRgba[3]);
    pass.depthAttachment.texture = t.depth.texture;
    pass.depthAttachment.loadAction = pendingDepth ? MTLLoadActionClear : MTLLoadActionLoad;
    pass.depthAttachment.storeAction = ms ? MTLStoreActionUnknown : MTLStoreActionStore;
    pass.depthAttachment.clearDepth = pendingDepthValue;
    pass.stencilAttachment.texture = t.depth.texture;
    pass.stencilAttachment.loadAction = pendingStencil ? MTLLoadActionClear : MTLLoadActionLoad;
    pass.stencilAttachment.storeAction = ms ? MTLStoreActionUnknown : MTLStoreActionStore;
    pass.stencilAttachment.clearStencil = pendingStencilValue;
    if(ms)
    {
        // colour averaged, depth and stencil from sample 0 (the GUI layer drawn afterwards may test against them)
        pass.colorAttachments[0].resolveTexture = scene.colour.texture;
        pass.depthAttachment.resolveTexture = scene.depth.texture;
        pass.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
        pass.stencilAttachment.resolveTexture = scene.depth.texture;
        pass.stencilAttachment.stencilResolveFilter = MTLMultisampleStencilResolveFilterSample0;
    }
    if(ms && splitActive)
    {
        // cleared by the frame's first pass: what is in them is this frame's
        pmtlImage* extra[2] = { &msTarget.sun, &msTarget.geo };
        for(int i = 0; i < 2; i++)
        {
            pass.colorAttachments[1 + i].texture = extra[i]->texture;
            pass.colorAttachments[1 + i].loadAction = pendingSplit ? MTLLoadActionClear : MTLLoadActionLoad;
            pass.colorAttachments[1 + i].storeAction = MTLStoreActionStore;
            pass.colorAttachments[1 + i].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        }
        pendingSplit = false;
    }
    pendingColour = pendingDepth = pendingStencil = false;
    encoder = pmtlKeep([(id<MTLCommandBuffer>)cmd renderCommandEncoderWithDescriptor:pass]);
    rendering = encoder != nil;
    encoderGeneration++;
}

id<MTLRenderCommandEncoder> pmtlCore::Encoder()
{
    if(!rendering)
        BeginRendering();
    return encoder;
}

static void EndPass(id<MTLRenderCommandEncoder> encoder, bool multisampled, bool resolve)
{
    if(multisampled)
    {
        MTLStoreAction action = resolve ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionStore;
        [encoder setColorStoreAction:action atIndex:0];
        [encoder setDepthStoreAction:action];
        [encoder setStencilStoreAction:action];
    }
    [encoder endEncoding];
}

void pmtlCore::EndRendering()
{
    // a clear still waiting for its pass: the target must hold it before anyone reads it
    if(!rendering && frameOpen && (pendingColour || pendingDepth || pendingStencil))
        BeginRendering();
    if(!rendering)
        return;
    // the pass carries resolve textures, and Metal then refuses a plain store: the scene images get what is drawn
    // so far, and ResolveTarget resolves again at the end
    EndPass(encoder, msActive, msActive);
    pmtlDrop(encoder);
    encoder = nil;
    rendering = false;
}

// the pass on the multisampled target ends with a resolve (an empty one when none is open). The multisampled
// target is stored, not discarded: a frame that draws without clearing (movies) loads it.
void pmtlCore::ResolveTarget()
{
    if(!msActive)
        return;
    if(!rendering)
        BeginRendering();
    if(rendering)
    {
        EndPass(encoder, true, true);
        pmtlDrop(encoder);
        encoder = nil;
        rendering = false;
    }
    msActive = false;
    if(splitActive && splitDrawn && splitPass && scene.colour.texture)
    {
        // the sun, traced once a pixel, added to the resolved colour
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = scene.colour.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [(id<MTLCommandBuffer>)cmd renderCommandEncoderWithDescriptor:pass];
        if(enc)
        {
            splitPass(splitPassArg, (__bridge void*)enc);
            [enc endEncoding];
        }
    }
    splitActive = false;
}

//-----------------------------------------------------------------------------
// The core's own passes: clear and present
//-----------------------------------------------------------------------------

static const char s_passSource[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct PresentOut { float4 position [[position]]; float2 uv; };\n"
    // the scene image's first row is the top one; clip y points up
    "vertex PresentOut presentVertex(uint vid [[vertex_id]])\n"
    "{\n"
    "    float2 p = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);\n"
    "    PresentOut o;\n"
    "    o.position = float4(p, 0.0, 1.0);\n"
    "    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);\n"
    "    return o;\n"
    "}\n"
    "fragment float4 presentFragment(PresentOut in [[stage_in]], texture2d<float> image [[texture(1)]],\n"
    "                                sampler imageSampler [[sampler(1)]], constant float& invGamma [[buffer(14)]])\n"
    "{\n"
    "    float3 c = image.sample(imageSampler, in.uv).rgb;\n"
    "    return float4(invGamma == 1.0 ? c : pow(c, float3(invGamma)), 1.0);\n"
    "}\n"
    "struct Clear { float4 colour; float depth; };\n"
    "struct ClearOut { float4 position [[position]]; };\n"
    "vertex ClearOut clearVertex(uint vid [[vertex_id]], constant Clear& clear [[buffer(14)]])\n"
    "{\n"
    "    ClearOut o;\n"
    "    o.position = float4(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0, clear.depth, 1.0);\n"
    "    return o;\n"
    "}\n"
    "fragment float4 clearFragment(constant Clear& clear [[buffer(14)]])\n"
    "{\n"
    "    return clear.colour;\n"
    "}\n";

bool pmtlCore::CreatePasses()
{
    id<MTLFunction> presentVS = NewFunctionFromSource("present", s_passSource, "presentVertex");
    id<MTLFunction> presentFS = NewFunctionFromSource("present", s_passSource, "presentFragment");
    clearVertex = pmtlKeep(NewFunctionFromSource("clear", s_passSource, "clearVertex"));
    clearFragment = pmtlKeep(NewFunctionFromSource("clear", s_passSource, "clearFragment"));
    if(!presentVS || !presentFS || !clearVertex || !clearFragment)
        return false;

    MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = presentVS;
    d.fragmentFunction = presentFS;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError* error = nil;
    presentPipeline = pmtlKeep([Device() newRenderPipelineStateWithDescriptor:d error:&error]);
    if(!presentPipeline)
    {
        fprintf(stderr, "PDDI: present pass not made: %s\n", error ? [[error localizedDescription] UTF8String] : "");
        return false;
    }
    MTLSamplerDescriptor* s = [MTLSamplerDescriptor new];
    s.minFilter = s.magFilter = MTLSamplerMinMagFilterLinear;
    s.sAddressMode = s.tAddressMode = MTLSamplerAddressModeClampToEdge;
    presentSampler = pmtlKeep([Device() newSamplerStateWithDescriptor:s]);

    for(int z = 0; z < 2; z++)
    {
        for(int st = 0; st < 2; st++)
        {
            MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
            ds.depthCompareFunction = MTLCompareFunctionAlways;
            ds.depthWriteEnabled = z != 0;
            if(st)
            {
                MTLStencilDescriptor* replace = [MTLStencilDescriptor new];
                replace.stencilCompareFunction = MTLCompareFunctionAlways;
                replace.stencilFailureOperation = MTLStencilOperationReplace;
                replace.depthFailureOperation = MTLStencilOperationReplace;
                replace.depthStencilPassOperation = MTLStencilOperationReplace;
                replace.readMask = 0xff;
                replace.writeMask = 0xff;
                ds.frontFaceStencil = replace;
                ds.backFaceStencil = replace;
            }
            clearDepthStencil[z][st] = pmtlKeep([Device() newDepthStencilStateWithDescriptor:ds]);
        }
    }
    return presentSampler != nil;
}

void pmtlCore::Clear(bool clearColour, const float* rgba, bool clearDepth, float depth, bool clearStencil,
                     unsigned stencil, const int* rect)
{
    if(!clearColour && !clearDepth && !clearStencil)
        return;
    if(!frameOpen)
        BeginFrame();
    static const float kBlack[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if(!rgba)
        rgba = kBlack;
    int w = Width(), h = Height();
    int r[4] = { 0, 0, w, h };
    if(rect)
    {
        int x0 = rect[0] < 0 ? 0 : rect[0];
        int y0 = rect[1] < 0 ? 0 : rect[1];
        int x1 = rect[0] + rect[2] > w ? w : rect[0] + rect[2];
        int y1 = rect[1] + rect[3] > h ? h : rect[1] + rect[3];
        if(x1 <= x0 || y1 <= y0)
            return;
        r[0] = x0;
        r[1] = y0;
        r[2] = x1 - x0;
        r[3] = y1 - y0;
    }
    if(!rendering && r[0] == 0 && r[1] == 0 && r[2] == w && r[3] == h)
    {
        // no pass open: the next one starts with these (a later clear of the same buffer replaces an earlier one)
        if(clearColour)
        {
            pendingColour = true;
            memcpy(pendingRgba, rgba, sizeof(pendingRgba));
        }
        if(clearDepth)
        {
            pendingDepth = true;
            pendingDepthValue = depth;
        }
        if(clearStencil)
        {
            pendingStencil = true;
            pendingStencilValue = stencil;
        }
        return;
    }
    DrawClear(clearColour, rgba, clearDepth, depth, clearStencil, stencil, r);
}

// a triangle over the rectangle, depth test always, stencil replaced; pipeline states per sample count, made on
// first use
void pmtlCore::DrawClear(bool clearColour, const float* rgba, bool clearDepth, float depth, bool clearStencil,
                         unsigned stencil, const int* rect)
{
    id<MTLRenderCommandEncoder> enc = Encoder();
    if(!enc)
        return;
    int samples = ActiveSamples();
    int samplesLog2 = 0;
    while((1 << samplesLog2) < samples && samplesLog2 < 3)
        samplesLog2++;
    const bool split = SplitActive();
    pmtlRenderPipelineRef& pipeline = clearPipelines[samplesLog2][clearColour ? 1 : 0][split ? 1 : 0];
    if(!pipeline)
    {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = clearVertex;
        d.fragmentFunction = clearFragment;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.colorAttachments[0].writeMask = clearColour ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
        if(split)
        {
            d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
            d.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
            d.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA32Float;
            d.colorAttachments[2].writeMask = MTLColorWriteMaskNone;
        }
        d.depthAttachmentPixelFormat = (MTLPixelFormat)depthFormat;
        d.stencilAttachmentPixelFormat = (MTLPixelFormat)depthFormat;
        d.rasterSampleCount = samples;
        NSError* error = nil;
        pipeline = pmtlKeep([Device() newRenderPipelineStateWithDescriptor:d error:&error]);
        if(!pipeline)
        {
            fprintf(stderr, "PDDI: clear pass not made: %s\n", error ? [[error localizedDescription] UTF8String] : "");
            return;
        }
    }
    struct { float colour[4]; float depth; float pad[3]; } clear;
    memset(&clear, 0, sizeof(clear));
    memcpy(clear.colour, rgba, sizeof(clear.colour));
    clear.depth = depth;
    MTLViewport viewport = { 0.0, 0.0, (double)Width(), (double)Height(), 0.0, 1.0 };
    MTLScissorRect scissor = { (NSUInteger)rect[0], (NSUInteger)rect[1], (NSUInteger)rect[2], (NSUInteger)rect[3] };
    [enc setRenderPipelineState:pipeline];
    [enc setDepthStencilState:clearDepthStencil[clearDepth ? 1 : 0][clearStencil ? 1 : 0]];
    [enc setStencilReferenceValue:stencil];
    [enc setViewport:viewport];
    [enc setScissorRect:scissor];
    [enc setCullMode:MTLCullModeNone];
    [enc setTriangleFillMode:MTLTriangleFillModeFill];
    [enc setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
    [enc setVertexBytes:&clear length:sizeof(clear) atIndex:PMTL_BUFFER_PUSH];
    [enc setFragmentBytes:&clear length:sizeof(clear) atIndex:PMTL_BUFFER_PUSH];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    encoderGeneration++;        // the caller's state on the encoder is gone
}

void pmtlCore::RequestReadback(void (*done)(const unsigned char*, int, int))
{
    pendingReadback = done;
}

// (completion handlers run one at a time, in the order committed)
static void GpuLog(id<MTLCommandBuffer> done, int which)
{
    static double s_sum[2], s_worst[2];
    static int s_frames;
    double t = ([done GPUEndTime] - [done GPUStartTime]) * 1000.0;
    s_sum[which] += t;
    s_worst[which] = t > s_worst[which] ? t : s_worst[which];
    if(which == 1 && ++s_frames == 300)
    {
        fprintf(stderr, "[gpu] upload %.2f ms (worst %.2f), frame %.2f ms (worst %.2f)\n", s_sum[0] / s_frames,
                s_worst[0], s_sum[1] / s_frames, s_worst[1]);
        s_sum[0] = s_sum[1] = s_worst[0] = s_worst[1] = 0.0;
        s_frames = 0;
    }
}

void pmtlCore::Present(float gamma, SDL_Window* window)
{
    if(!frameOpen)
        BeginFrame();
    ResolveTarget();
    EndRendering();
    Frame& fr = frames[frame];
    id<MTLCommandBuffer> commands = cmd;

    if(pendingReadback && scene.colour.texture)
    {
        int w = scene.colour.width, h = scene.colour.height;
        size_t size = (size_t)w * h * 4;
        if(fr.readback.size < size)
        {
            Retire(fr.readback);
            CreateBuffer(size, true, &fr.readback);
        }
        if(fr.readback.buffer)
        {
            id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
            [blit copyFromTexture:scene.colour.texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(w, h, 1) toBuffer:fr.readback.buffer destinationOffset:0
           destinationBytesPerRow:(NSUInteger)w * 4 destinationBytesPerImage:size];
            [blit endEncoding];
            fr.readbackDone = pendingReadback;
            fr.readbackWidth = w;
            fr.readbackHeight = h;
        }
        pendingReadback = NULL;
    }

    // a drawable to present into: none while minimised or hidden (asking for one would wait a second for nothing)
    bool hidden = (SDL_GetWindowFlags(window) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)) != 0;
    CAMetalLayer* l = (CAMetalLayer*)layer;
    int w = 0, h = 0;
    SDL_Metal_GetDrawableSize(window, &w, &h);
    if(w > 0 && h > 0 && (w != layerWidth || h != layerHeight))
    {
        l.drawableSize = CGSizeMake(w, h);
        layerWidth = w;
        layerHeight = h;
    }
    id<CAMetalDrawable> drawable = !hidden && layerWidth > 0 && scene.colour.texture ? [l nextDrawable] : nil;
    if(drawable)
    {
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [commands renderCommandEncoderWithDescriptor:pass];
        float invGamma = gamma > 0.0f ? 1.0f / gamma : 1.0f;
        if(invGamma > 0.999f && invGamma < 1.001f)
            invGamma = 1.0f;
        [enc setRenderPipelineState:presentPipeline];
        [enc setFragmentTexture:scene.colour.texture atIndex:1];
        [enc setFragmentSamplerState:presentSampler atIndex:1];
        [enc setFragmentBytes:&invGamma length:sizeof(invGamma) atIndex:PMTL_BUFFER_PUSH];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [commands presentDrawable:drawable];
    }

    pmtlSunEndFrame();      // the sun's scene for this frame's draws, built in the upload command buffer
    if(uploadBlit)
    {
        [(id<MTLBlitCommandEncoder>)uploadBlit endEncoding];
        pmtlDrop(uploadBlit);
        uploadBlit = nil;
    }
    // SHAR_MTL_GPU_LOG=1: the time the GPU spent on the upload command buffer (the sun's builds and bakes) and on the
    // frame's, mean and worst over 300 frames
    static int s_gpuLog = -1;
    if(s_gpuLog < 0)
        s_gpuLog = getenv("SHAR_MTL_GPU_LOG") ? 1 : 0;
    if(upload && s_gpuLog)
        [(id<MTLCommandBuffer>)upload addCompletedHandler:^(id<MTLCommandBuffer> done) { GpuLog(done, 0); }];
    if(s_gpuLog)
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) { GpuLog(done, 1); }];
    if(upload)
    {
        [(id<MTLCommandBuffer>)upload commit];
        pmtlDrop(upload);
        upload = nil;
    }
    pmtlCore* core = this;
    const unsigned long long frameSerial = fr.serial;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done)
    {
        if([done status] == MTLCommandBufferStatusError)
        {
            static bool s_reported = false;
            if(!s_reported)
                fprintf(stderr, "PDDI: Metal command buffer failed: %s\n",
                        [done error] ? [[[done error] localizedDescription] UTF8String] : "");
            s_reported = true;
        }
        pthread_mutex_lock(&core->frameLock);
        if(core->completed < frameSerial)
            core->completed = frameSerial;
        pthread_cond_broadcast(&core->frameDone);
        pthread_mutex_unlock(&core->frameLock);
    }];
    [commands commit];
    commands = nil;
    pmtlDrop(cmd);
    cmd = nil;
    frameOpen = false;
    frame = (frame + 1) % pmtlFrames;

    // the frame's autoreleased objects (encoders, descriptors, the drawable) go with it
    if(pool && pthread_equal(poolThread, pthread_self()))
        objc_autoreleasePoolPop(pool);
    pool = objc_autoreleasePoolPush();
    poolThread = pthread_self();
}

//-----------------------------------------------------------------------------
// Start (platform layer)
//-----------------------------------------------------------------------------

bool pmtlStart(SDL_Window* window)
{
    if(g_pmtl)
        return true;
    pmtlCore* core = new pmtlCore;
    g_pmtl = core;      // Init's helpers use it
    if(!core->Init(window))
    {
        core->Shutdown();
        delete core;
        g_pmtl = NULL;
        return false;
    }
    return true;
}

bool pmtlActive()
{
    return g_pmtl != NULL;
}

// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: user post-processing shaders on the Metal renderer (as vk/vkpost.cpp and gl/glpost.cpp; format:
// shaders/README.md). post.ini, the pragmas and the uniforms are the GL renderer's: keep the three in step.
//=============================================================================

// The passes see what they see in GL and Vulkan. Their images are kept bottom row first, as GL's textures: the frame
// (stored top row first in Metal, as in Vulkan) is copied in flipped, depth through a small pass into an R32F image
// (uDepth, flipped too), and each pass draws a screen triangle with vUV = 0,0 at the bottom left, so texture(),
// gl_FragCoord and ViewPosition() agree with GL. The last pass draws back into the frame the other way up (its
// gl_FragCoord.y counts from the top: only dither patterns notice).
//
// Which way up: Metal has no negative viewport and its clip y points up. Where the Vulkan code draws with a positive
// viewport height (into a pass image) the vertex function is the one built with shar_msl_options.flipVertexY, where
// it draws with a negative one (the last pass, into the frame) the plain one; every program has a pipeline state for
// each (PASS_IMAGE, PASS_FRAME). Blits cannot flip either: the frame is copied in by a drawn pass.
//
// The passes' GLSL goes through shar_glsl_compile as in Vulkan and from SPIR-V to Metal functions
// (pmtlCore::NewFunction): the block (binding 0) is fragment buffer 0, a sampler at binding N is texture N and
// sampler N. A pass named *.spv is SPIR-V written for the Vulkan renderer (shaders/README.md, Vulkan passes): taken
// as it is with the same fixed interface (s_spirvVertexSource's vUV, the block at binding 0 laid out as below, the
// samplers at bindings 1 up in U_* order); its pragmas come from the source beside it (same name, .frag).
//
// As in Vulkan (not GL: its multisampled depth is a renderbuffer): a pass with #pragma shar_depth_samples gets,
// while anti-aliasing is on, SHAR_DEPTH_SAMPLES, uDepthMS and DepthSample(): built again when that changes. There
// are no layouts to move: the multisampled depth buffer is simply not attached while the passes read it.

#include <pddi/mtl/mtlpost.hpp>
#include <pddi/mtl/mtlpipeline.hpp>
#include <pddi/gl/glcustom.hpp>

#include <SDL2/SDL.h>
#include <shar_glslang.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <png.h>

static const char* s_passVertexSource =
    "#version 330 core\n"
    "out vec2 vUV;\n"
    "void main()\n"
    "{\n"
    "    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);\n"
    "    vUV = p * 0.5 + 0.5;\n"
    "    gl_Position = vec4(p, 0.0, 1.0);\n"
    "}\n";

// as glpost.cpp's s_passHeader
static const char* s_passHeader =
    "#version 330 core\n"
    "in vec2 vUV;\n"
    "out vec4 fragColour;\n"
    "uniform sampler2D uScene;\n"
    "uniform sampler2D uOriginal;\n"
    "uniform sampler2D uDepth;\n"
    "uniform vec2 uResolution;\n"
    "uniform float uTime;\n"
    "uniform int uFrame;\n"
    "uniform float uNear;\n"
    "uniform float uFar;\n"
    "uniform mat4 uProjection;\n"
    "uniform mat4 uInverseProjection;\n"
    "vec3 ViewPosition(vec2 uv)\n"
    "{\n"
    "    vec4 p = uInverseProjection * vec4(uv * 2.0 - 1.0, texture(uDepth, uv).r * 2.0 - 1.0, 1.0);\n"
    "    return p.xyz / p.w;\n"
    "}\n"
    "float LinearDepth(vec2 uv)\n"
    "{\n"
    "    float d = texture(uDepth, uv).r;\n"
    "    if(uFar <= 0.0)\n"
    "        return d;\n"
    "    float z = d * 2.0 - 1.0;\n"
    "    return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear));\n"
    "}\n"
    "#line 1\n";

// #pragma shar_depth_samples: raw depth of one sample of a pixel, the pixel counted as vUV * uResolution counts it
// (the image is stored top row first); pixels outside the picture are clamped
static const char* s_depthSamplesHeader =
    "#define SHAR_DEPTH_SAMPLES %d\n"
    "uniform sampler2DMS uDepthMS;\n"
    "float DepthSample(ivec2 pixel, int s)\n"
    "{\n"
    "    ivec2 size = textureSize(uDepthMS);\n"
    "    pixel = clamp(pixel, ivec2(0), size - 1);\n"
    "    return texelFetch(uDepthMS, ivec2(pixel.x, size.y - 1 - pixel.y), s).r;\n"
    "}\n";

// the screen triangle for SPIR-V passes: vUV at location 0
static const char* s_spirvVertexSource =
    "#version 450\n"
    "layout(location = 0) out vec2 vUV;\n"
    "void main()\n"
    "{\n"
    "    vec2 p = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);\n"
    "    vUV = p * 0.5 + 0.5;\n"
    "    gl_Position = vec4(p, 0.0, 1.0);\n"
    "}\n";

// The module's own passes, written in Metal Shading Language: no uniform block, and the depth buffer is read as
// what it is (depth2d: Metal defines sampling a depth format only through that type).
// - copyFragment: the source as it is. With copyVertexFrame's triangle (clip y up, the target's first row at the
//   top) and uv 0,0 at the bottom left, the source's first row lands in the target's last: the flipped copy of the
//   frame. With copyVertexImage's (first row at uv.y = 0) rows keep their place: one pass image into another.
// - depthFragment: the depth buffer flipped into the R32F image for uDepth (vkpost.cpp's s_depthFragmentSource)
static const char s_copySource[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct CopyOut { float4 position [[position]]; float2 uv; };\n"
    "vertex CopyOut copyVertexImage(uint vid [[vertex_id]])\n"
    "{\n"
    "    float2 p = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);\n"
    "    CopyOut o;\n"
    "    o.position = float4(p.x, -p.y, 0.0, 1.0);\n"
    "    o.uv = p * 0.5 + 0.5;\n"
    "    return o;\n"
    "}\n"
    "vertex CopyOut copyVertexFrame(uint vid [[vertex_id]])\n"
    "{\n"
    "    float2 p = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);\n"
    "    CopyOut o;\n"
    "    o.position = float4(p, 0.0, 1.0);\n"
    "    o.uv = p * 0.5 + 0.5;\n"
    "    return o;\n"
    "}\n"
    "fragment float4 copyFragment(CopyOut in [[stage_in]], texture2d<float> image [[texture(1)]],\n"
    "                             sampler imageSampler [[sampler(1)]])\n"
    "{\n"
    "    return image.sample(imageSampler, in.uv);\n"
    "}\n"
    "fragment float4 depthFragment(CopyOut in [[stage_in]], depth2d<float> image [[texture(1)]],\n"
    "                              sampler imageSampler [[sampler(1)]])\n"
    "{\n"
    "    return float4(image.sample(imageSampler, float2(in.uv.x, 1.0 - in.uv.y)));\n"
    "}\n";

const int MAX_PASSES = 16;
const int MAX_PASS_TEXTURES = 4;
const int SAMPLER_BINDINGS = 4 + MAX_PASS_TEXTURES;     // uScene, uOriginal, uDepth, the pass's images, uDepthMS
const int COPY_BINDING = 1;                             // s_copySource's texture and sampler index

enum { U_SCENE, U_ORIGINAL, U_DEPTH, U_TEXTURE0, U_DEPTH_MS = U_TEXTURE0 + MAX_PASS_TEXTURES };      // samplers
enum { P_RESOLUTION, P_TIME, P_FRAME, P_NEAR, P_FAR, P_PROJECTION, P_INVERSE, P_COUNT };    // block members
static const char* s_blockNames[P_COUNT] = { "uResolution", "uTime", "uFrame", "uNear", "uFar", "uProjection",
                                             "uInverseProjection" };
static const int s_spirvOffsets[P_COUNT] = { 0, 8, 12, 16, 20, 32, 96 };    // std140, as the block's declaration
const int SPIRV_BLOCK_SIZE = 160;

// what a pass draws into: one of the module's images (bottom row first) or the frame (top row first)
enum { PASS_IMAGE, PASS_FRAME, PASS_TARGETS };

struct Image
{
    char path[600];
    time_t mtime;
    pmtlImage image;            // no texture: could not be read
};
static Image s_images[MAX_PASSES * 2 * MAX_PASS_TEXTURES];
static int s_imageCount;

struct Program
{
    pmtlRenderPipelineRef pipeline[PASS_TARGETS];
    int blockSize;
    int offset[P_COUNT];
    int binding[SAMPLER_BINDINGS];      // texture and sampler index
};

struct Pass
{
    char file[256];
    time_t mtime;
    Program program;
    bool ok;
    bool usesDepth;
    bool wantsDepthSamples;     // #pragma shar_depth_samples
    int depthSamples;           // what it was built for (0: without uDepthMS)
    bool beginsEffect;
    float scale;
    pmtlImage target;           // its own target when scaled
    int textureCount;
    char textureName[MAX_PASS_TEXTURES][64];
    int textureImage[MAX_PASS_TEXTURES];
};

static Pass s_passes[PGL_POST_STAGES][MAX_PASSES];
static int s_passCount[PGL_POST_STAGES];
static char s_folder[512];
static time_t s_iniTime;
static Uint32 s_lastCheck;
static int s_state = 0;         // 0 not set up, 1 set up, -1 off (SHAR_POST=0)

static pmtlSamplerRef s_linear, s_nearest;
static pmtlRenderPipelineRef s_depthCopy;               // depth buffer -> s_depth
static pmtlRenderPipelineRef s_frameCopy;               // the frame -> a pass image, flipped
static pmtlRenderPipelineRef s_imageCopy;               // a pass image -> another of a different size
static pmtlImage s_original, s_pingPong[2], s_depth;    // bottom row first
static pmtlFunctionRef s_spirvVertex[PASS_TARGETS];     // SPIR-V passes' vertex stage

// The GLSL passes' vertex stage: every pass links the same source, so its SPIR-V is the same module each time and
// its two Metal functions are made once. Compared word for word: a module that differs gets functions of its own.
static unsigned* s_vertexWords;
static size_t s_vertexCount;
static pmtlFunctionRef s_vertex[PASS_TARGETS];

static time_t FileTime(const char* path)
{
    struct stat st;
    return stat(path, &st) == 0 ? st.st_mtime : 0;
}

// NUL-terminated; size (if given) gets the bytes read
static char* ReadFile(const char* path, long* sizeOut = NULL)
{
    FILE* f = fopen(path, "rb");
    if(!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* text = (char*)malloc(size + 1);
    if(text)
    {
        size = (long)fread(text, 1, size, f);
        text[size] = 0;
        if(sizeOut)
            *sizeOut = size;
    }
    fclose(f);
    return text;
}

//-----------------------------------------------------------------------------
// Programs
//-----------------------------------------------------------------------------

static void ReleaseProgram(Program& p)
{
    for(int t = 0; t < PASS_TARGETS; t++)
        g_pmtl->RetireObject(p.pipeline[t]);
    memset(&p, 0, sizeof(p));
}

// a screen triangle into one single-sampled colour image, nothing blended, no depth
static id<MTLRenderPipelineState> CreatePipeline(const char* name, id<MTLFunction> vertex, id<MTLFunction> fragment,
                                                 unsigned format)
{
    if(!vertex || !fragment)
        return nil;
    MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = vertex;
    d.fragmentFunction = fragment;
    d.colorAttachments[0].pixelFormat = (MTLPixelFormat)format;
    NSError* error = nil;
    id<MTLRenderPipelineState> pipeline = [g_pmtl->Device() newRenderPipelineStateWithDescriptor:d error:&error];
    if(!pipeline)
        fprintf(stderr, "PDDI: post-processing: %s: no pipeline state: %s\n", name,
                error ? [[error localizedDescription] UTF8String] : "");
    return pipeline;
}

// both ways up of a vertex module: flipped for the pass images, plain for the frame
static bool VertexFunctions(const char* name, const unsigned* words, size_t count, id<MTLFunction> __strong* out)
{
    for(int t = 0; t < PASS_TARGETS; t++)
    {
        shar_msl_options options;
        memset(&options, 0, sizeof(options));
        options.flipVertexY = t == PASS_IMAGE;
        char label[160];
        snprintf(label, sizeof(label), "%s %s", name, t == PASS_IMAGE ? "image" : "frame");
        out[t] = g_pmtl->NewFunction(label, words, count, 0, &options, NULL);
        if(!out[t])
            return false;
    }
    return true;
}

static bool PassVertexFunctions(const unsigned* words, size_t count, id<MTLFunction> __strong* out)
{
    if(s_vertexWords && s_vertexCount == count && memcmp(s_vertexWords, words, count * sizeof(unsigned)) == 0)
    {
        for(int t = 0; t < PASS_TARGETS; t++)
            out[t] = s_vertex[t];
        return true;
    }
    if(!VertexFunctions("post-processing vertex", words, count, out))
        return false;
    if(!s_vertexWords)
    {
        s_vertexWords = (unsigned*)malloc(count * sizeof(unsigned));
        if(s_vertexWords)
        {
            memcpy(s_vertexWords, words, count * sizeof(unsigned));
            s_vertexCount = count;
            for(int t = 0; t < PASS_TARGETS; t++)
                s_vertex[t] = pmtlKeep(out[t]);
        }
    }
    return true;
}

static bool CreatePipelines(Program& p, const char* name, id<MTLFunction> __strong* vertex, id<MTLFunction> fragment)
{
    for(int t = 0; t < PASS_TARGETS; t++)
    {
        p.pipeline[t] = pmtlKeep(CreatePipeline(name, vertex[t], fragment, PMTL_FORMAT_RGBA8));
        if(!p.pipeline[t])
            return false;
    }
    return true;
}

// samplerNames: the extra samplers' names (the pass's images), in binding order after the three standard ones
static bool BuildProgram(Program& p, const char* name, const char* fragmentHeader, const char* fragment,
                         char (*samplerNames)[64], int samplerCount)
{
    memset(&p, 0, sizeof(p));
    shar_glsl_program compiled;
    if(!shar_glsl_compile(name, NULL, s_passVertexSource, fragmentHeader, fragment, &compiled))
    {
        fprintf(stderr, "PDDI: post-processing: %s\n", compiled.log ? compiled.log : name);
        shar_glsl_free(&compiled);
        return false;
    }
    p.blockSize = compiled.blockSize;
    for(int i = 0; i < P_COUNT; i++)
        p.offset[i] = -1;
    for(int i = 0; i < SAMPLER_BINDINGS; i++)
        p.binding[i] = -1;
    bool ok = true;
    for(int i = 0; i < compiled.uniformCount; i++)
    {
        const shar_glsl_uniform& u = compiled.uniforms[i];
        if(u.offset >= 0)
        {
            for(int b = 0; b < P_COUNT; b++)
                if(strcmp(u.name, s_blockNames[b]) == 0)
                    p.offset[b] = u.offset;
            continue;
        }
        int slot = -1;
        if(strcmp(u.name, "uScene") == 0)
            slot = U_SCENE;
        else if(strcmp(u.name, "uOriginal") == 0)
            slot = U_ORIGINAL;
        else if(strcmp(u.name, "uDepth") == 0)
            slot = U_DEPTH;
        else if(strcmp(u.name, "uDepthMS") == 0)
            slot = U_DEPTH_MS;
        for(int t = 0; t < samplerCount && slot < 0; t++)
            if(strcmp(u.name, samplerNames[t]) == 0)
                slot = U_TEXTURE0 + t;
        if(slot >= 0)
            p.binding[slot] = u.binding;
        if(u.binding > SAMPLER_BINDINGS)
            ok = false;
    }
    if(ok)
    {
        id<MTLFunction> vertex[PASS_TARGETS];
        ok = PassVertexFunctions(compiled.vertex, compiled.vertexWords, vertex);
        id<MTLFunction> function = ok ? g_pmtl->NewFunction(name, compiled.fragment, compiled.fragmentWords, 1, NULL, NULL) : nil;
        ok = function && CreatePipelines(p, name, vertex, function);
    }
    shar_glsl_free(&compiled);
    if(!ok)
    {
        ReleaseProgram(p);
        return false;
    }
    return true;
}

// a SPIR-V fragment stage (words: count of them): checked for what the fixed interface allows, bindings read from its
// decorations
static bool BuildSpirvProgram(Program& p, const char* name, const unsigned* words, size_t count)
{
    memset(&p, 0, sizeof(p));
    if(!s_spirvVertex[PASS_IMAGE] || !s_spirvVertex[PASS_FRAME])
        return false;
    if(count < 5 || words[0] != 0x07230203)
    {
        fprintf(stderr, "PDDI: post-processing: %s is not SPIR-V\n", name);
        return false;
    }
    bool fragmentMain = false;
    for(int i = 0; i < SAMPLER_BINDINGS; i++)
        p.binding[i] = -1;
    for(size_t i = 5; i < count;)
    {
        unsigned op = words[i] & 0xffff, length = words[i] >> 16;
        if(length == 0 || i + length > count)
        {
            fprintf(stderr, "PDDI: post-processing: %s: damaged SPIR-V\n", name);
            return false;
        }
        if(op == 15 && length >= 4 && words[i + 1] == 4 && strcmp((const char*)&words[i + 3], "main") == 0)
            fragmentMain = true;                            // OpEntryPoint Fragment ... "main"
        if(op == 71 && length >= 4 && words[i + 2] == 34 && words[i + 3] != 0)
        {
            fprintf(stderr, "PDDI: post-processing: %s: only descriptor set 0\n", name);    // OpDecorate DescriptorSet
            return false;
        }
        if(op == 71 && length >= 4 && words[i + 2] == 33)  // OpDecorate Binding
        {
            unsigned b = words[i + 3];
            if(b > (unsigned)SAMPLER_BINDINGS)
            {
                fprintf(stderr, "PDDI: post-processing: %s: binding %u (0 block, 1-%d samplers)\n", name, b,
                        SAMPLER_BINDINGS);
                return false;
            }
            if(b > 0)
                p.binding[b - 1] = b;
        }
        i += length;
    }
    if(!fragmentMain)
    {
        fprintf(stderr, "PDDI: post-processing: %s has no fragment entry point \"main\"\n", name);
        return false;
    }
    p.blockSize = SPIRV_BLOCK_SIZE;
    memcpy(p.offset, s_spirvOffsets, sizeof(p.offset));
    id<MTLFunction> vertex[PASS_TARGETS];
    for(int t = 0; t < PASS_TARGETS; t++)
        vertex[t] = s_spirvVertex[t];
    id<MTLFunction> function = g_pmtl->NewFunction(name, words, count, 1, NULL, NULL);
    if(!function || !CreatePipelines(p, name, vertex, function))
    {
        ReleaseProgram(p);
        return false;
    }
    return true;
}

//-----------------------------------------------------------------------------
// Images (#pragma shar_texture)
//-----------------------------------------------------------------------------

static void PngError(png_structp png, png_const_charp message)
{
    fprintf(stderr, "PDDI: post-processing: PNG error: %s\n", message);
    longjmp(*(jmp_buf*)png_get_error_ptr(png), 1);
}

static void PngWarning(png_structp, png_const_charp)
{
}

// RGBA, rows as stored; the caller frees it. Kept apart from the upload: libpng leaves by longjmp, which must not
// cross a scope holding Metal objects.
static unsigned char* ReadPng(const char* path, int* widthOut, int* heightOut)
{
    FILE* f = fopen(path, "rb");
    if(!f)
        return NULL;
    jmp_buf failed;
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, &failed, PngError, PngWarning);
    png_infop info = png ? png_create_info_struct(png) : NULL;
    unsigned char* volatile pixels = NULL;
    png_bytep* volatile rows = NULL;
    volatile bool ok = false;
    if(png && info && setjmp(failed) == 0)
    {
        png_init_io(png, f);
        png_read_info(png, info);
        int depth = png_get_bit_depth(png, info);
        int type = png_get_color_type(png, info);
        if(type == PNG_COLOR_TYPE_PALETTE || depth < 8 || png_get_valid(png, info, PNG_INFO_tRNS))
            png_set_expand(png);
        if(type == PNG_COLOR_TYPE_GRAY || type == PNG_COLOR_TYPE_GRAY_ALPHA)
            png_set_gray_to_rgb(png);
        if(depth == 16)
            png_set_strip_16(png);
        if(!(type & PNG_COLOR_MASK_ALPHA) && !png_get_valid(png, info, PNG_INFO_tRNS))
            png_set_filler(png, 0xff, PNG_FILLER_AFTER);
        png_set_interlace_handling(png);
        png_read_update_info(png, info);
        int w = png_get_image_width(png, info);
        int h = png_get_image_height(png, info);
        pixels = (unsigned char*)malloc((size_t)w * h * 4);
        rows = (png_bytep*)malloc(h * sizeof(png_bytep));
        if(pixels && rows && png_get_rowbytes(png, info) == (png_uint_32)w * 4)
        {
            for(int y = 0; y < h; y++)
                rows[y] = pixels + (size_t)y * w * 4;
            png_read_image(png, rows);
            *widthOut = w;
            *heightOut = h;
            ok = true;
        }
    }
    if(png)
        png_destroy_read_struct(&png, info ? &info : NULL, NULL);
    free(rows);
    fclose(f);
    if(!ok)
    {
        free(pixels);
        return NULL;
    }
    return pixels;
}

// rows as stored (the image's top row at v = 0, as glpost.cpp uploads them)
static bool LoadPng(const char* path, pmtlImage* out)
{
    memset(out, 0, sizeof(*out));
    int w = 0, h = 0;
    unsigned char* pixels = ReadPng(path, &w, &h);
    if(!pixels)
        return false;
    bool ok = false;
    if(w > 0 && h > 0 && w <= g_pmtl->maxTextureSize && h <= g_pmtl->maxTextureSize)
    {
        // a staging buffer of its own (the upload's command buffer holds it until it has run), not the frame's ring:
        // an image can be larger than anything else that goes through there
        size_t size = (size_t)w * h * 4;
        id<MTLBuffer> staging = [g_pmtl->Device() newBufferWithBytes:pixels length:size options:MTLResourceStorageModeShared];
        if(staging && g_pmtl->CreateImage(w, h, 1, PMTL_FORMAT_RGBA8, 1, PMTL_USAGE_SAMPLED, out))
        {
            [g_pmtl->UploadBlit() copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:(NSUInteger)w * 4
                             sourceBytesPerImage:size sourceSize:MTLSizeMake(w, h, 1) toTexture:out->texture
                                destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            ok = true;
        }
    }
    free(pixels);
    return ok;
}

static int UseImage(const char* passFile, const char* file)
{
    char folder[300];
    snprintf(folder, sizeof(folder), "%s", passFile);
    char* slash = strrchr(folder, '/');
    if(slash)
        slash[1] = 0;
    else
        folder[0] = 0;
    char path[600];
    snprintf(path, sizeof(path), "%s/%s%s", s_folder, folder, file);
    time_t mtime = FileTime(path);
    for(int i = 0; i < s_imageCount; i++)
    {
        Image& image = s_images[i];
        if(strcmp(image.path, path) != 0)
            continue;
        if(image.mtime != mtime)
        {
            g_pmtl->Retire(image.image);
            LoadPng(path, &image.image);
            image.mtime = mtime;
        }
        return i;
    }
    if(s_imageCount == (int)(sizeof(s_images) / sizeof(s_images[0])))
        return -1;
    Image& image = s_images[s_imageCount];
    snprintf(image.path, sizeof(image.path), "%s", path);
    image.mtime = mtime;
    if(!LoadPng(path, &image.image))
        fprintf(stderr, "PDDI: post-processing: can't load %s (PNG)\n", path);
    return s_imageCount++;
}

//-----------------------------------------------------------------------------
// post.ini and the passes (as glpost.cpp)
//-----------------------------------------------------------------------------

static void BuildPass(Pass& p)
{
    char path[800];
    snprintf(path, sizeof(path), "%s/%s", s_folder, p.file);
    p.mtime = FileTime(path);
    ReleaseProgram(p.program);
    p.ok = false;
    size_t length = strlen(p.file);
    bool spirv = length > 4 && strcmp(p.file + length - 4, ".spv") == 0;
    char* binary = NULL;
    long binarySize = 0;
    if(spirv)
    {
        binary = ReadFile(path, &binarySize);
        if(!binary)
        {
            fprintf(stderr, "PDDI: post-processing: can't read %s\n", path);
            return;
        }
        snprintf(path + strlen(path) - 4, 5, ".frag");     // the pragmas' source, if any
    }
    char* source = ReadFile(path);
    if(spirv && !source)
        source = (char*)calloc(1, 1);
    if(!source)
    {
        fprintf(stderr, "PDDI: post-processing: can't read %s\n", path);
        return;
    }
    char header[4096];
    snprintf(header, sizeof(header), "%s", s_passHeader);
    char* lineMark = strstr(header, "#line 1\n");
    if(lineMark)
        *lineMark = 0;
    p.textureCount = 0;
    for(const char* t = strstr(source, "#pragma shar_texture"); t && p.textureCount < MAX_PASS_TEXTURES;
        t = strstr(t + 1, "#pragma shar_texture"))
    {
        char sampler[64], file[256];
        if(sscanf(t + strlen("#pragma shar_texture"), " %63s %255s", sampler, file) != 2)
            continue;
        int image = UseImage(p.file, file);
        if(image < 0)
            continue;
        if(strlen(header) + 100 < sizeof(header))
            snprintf(header + strlen(header), sizeof(header) - strlen(header), "uniform sampler2D %s;\n", sampler);
        snprintf(p.textureName[p.textureCount], sizeof(p.textureName[0]), "%s", sampler);
        p.textureImage[p.textureCount] = image;
        p.textureCount++;
    }
    p.wantsDepthSamples = !spirv && strstr(source, "#pragma shar_depth_samples") != NULL;
    p.depthSamples = p.wantsDepthSamples ? g_pmtl->DepthSamples() : 0;
    if(p.depthSamples > 0)
        snprintf(header + strlen(header), sizeof(header) - strlen(header), s_depthSamplesHeader, p.depthSamples);
    snprintf(header + strlen(header), sizeof(header) - strlen(header), "#line 1\n");
    if(spirv)
    {
        snprintf(path, sizeof(path), "%s/%s", s_folder, p.file);
        p.ok = BuildSpirvProgram(p.program, path, (const unsigned*)binary, (size_t)binarySize / 4);
        free(binary);
    }
    else
        p.ok = BuildProgram(p.program, path, header, source, p.textureName, p.textureCount);
    p.usesDepth = p.ok && p.program.binding[U_DEPTH] >= 0;
    p.beginsEffect = strstr(source, "#pragma shar_original") != NULL;
    p.scale = 1.0f;
    const char* scale = strstr(source, "#pragma shar_scale");
    if(scale && sscanf(scale + strlen("#pragma shar_scale"), " %f", &p.scale) == 1)
        p.scale = p.scale < 0.1f ? 0.1f : p.scale > 1.0f ? 1.0f : p.scale;
    else
        p.scale = 1.0f;
    free(source);
}

// Shadows High draws single-sampled (ray tracing shades every sample of a multisampled target here), so while the
// anti-aliasing setting is on the scene stage ends with the packs' fxaa pass instead: the pack's own if it has one
// (and does not list it), else vanilla-pack's beside it
static bool s_fxaa;

static bool FxaaWanted()
{
    return g_pmtl && g_pmtl->SamplesHeldBack();
}

static void AddFxaa()
{
    static const char* const kFiles[] = { "post/fxaa.glsl", "../vanilla-pack/post/fxaa.glsl" };
    int& count = s_passCount[PGL_POST_SCENE];
    for(int i = 0; i < count; i++)
        if(strstr(s_passes[PGL_POST_SCENE][i].file, "fxaa"))
            return;
    if(count == MAX_PASSES)
        return;
    for(int f = 0; f < 2; f++)
    {
        char path[800];
        snprintf(path, sizeof(path), "%s/%s", s_folder, kFiles[f]);
        if(!FileTime(path))
            continue;
        Pass& p = s_passes[PGL_POST_SCENE][count++];
        pmtlImage target = p.target;    // kept (resized as needed)
        memset(&p, 0, sizeof(p));
        p.target = target;
        snprintf(p.file, sizeof(p.file), "%s", kFiles[f]);
        BuildPass(p);
        return;
    }
}

static void LoadConfig()
{
    s_fxaa = FxaaWanted();
    for(int s = 0; s < PGL_POST_STAGES; s++)
    {
        for(int i = 0; i < s_passCount[s]; i++)
            ReleaseProgram(s_passes[s][i].program);
        s_passCount[s] = 0;
    }
    char path[600];
    snprintf(path, sizeof(path), "%s/post.ini", s_folder);
    s_iniTime = FileTime(path);
    char* text = ReadFile(path);
    if(!text)
        return;
    int stage = -1;
    for(char* line = strtok(text, "\r\n"); line; line = strtok(NULL, "\r\n"))
    {
        char* c = strpbrk(line, "#;");
        if(c)
            *c = 0;
        while(*line == ' ' || *line == '\t')
            line++;
        char* end = line + strlen(line);
        while(end > line && (end[-1] == ' ' || end[-1] == '\t'))
            *--end = 0;
        if(!*line)
            continue;
        if(strcmp(line, "[scene]") == 0)
            stage = PGL_POST_SCENE;
        else if(strcmp(line, "[final]") == 0)
            stage = PGL_POST_FINAL;
        else if(line[0] == '[')
        {
            fprintf(stderr, "PDDI: post-processing: unknown section %s in %s\n", line, path);
            stage = -1;
        }
        else if(stage < 0)
            fprintf(stderr, "PDDI: post-processing: %s is outside [scene] or [final] in %s\n", line, path);
        else if(s_passCount[stage] == MAX_PASSES)
            fprintf(stderr, "PDDI: post-processing: more than %d passes in a stage, %s left out\n", MAX_PASSES, line);
        else
        {
            Pass& p = s_passes[stage][s_passCount[stage]++];
            pmtlImage target = p.target;    // kept (resized as needed)
            memset(&p, 0, sizeof(p));
            p.target = target;
            snprintf(p.file, sizeof(p.file), "%s", line);
            BuildPass(p);
        }
    }
    free(text);
    if(s_fxaa)
        AddFxaa();
    for(int s = 0; s < PGL_POST_STAGES; s++)
    {
        if(!s_passCount[s])
            continue;
        fprintf(stderr, "PDDI: post-processing, %s stage:", s == PGL_POST_SCENE ? "scene" : "final");
        for(int i = 0; i < s_passCount[s]; i++)
            fprintf(stderr, " %s%s", s_passes[s][i].file, s_passes[s][i].ok ? "" : " (failed)");
        fprintf(stderr, "\n");
    }
}

static bool Setup()
{
    MTLSamplerDescriptor* s = [MTLSamplerDescriptor new];
    s.sAddressMode = s.tAddressMode = s.rAddressMode = MTLSamplerAddressModeClampToEdge;
    s.minFilter = s.magFilter = MTLSamplerMinMagFilterLinear;
    s_linear = pmtlKeep([g_pmtl->Device() newSamplerStateWithDescriptor:s]);
    s.minFilter = s.magFilter = MTLSamplerMinMagFilterNearest;
    s_nearest = pmtlKeep([g_pmtl->Device() newSamplerStateWithDescriptor:s]);
    if(!s_linear || !s_nearest)
        return false;

    const char* name = "post-processing copy";
    id<MTLFunction> imageVertex = g_pmtl->NewFunctionFromSource(name, s_copySource, "copyVertexImage");
    id<MTLFunction> frameVertex = g_pmtl->NewFunctionFromSource(name, s_copySource, "copyVertexFrame");
    id<MTLFunction> copy = g_pmtl->NewFunctionFromSource(name, s_copySource, "copyFragment");
    id<MTLFunction> depth = g_pmtl->NewFunctionFromSource(name, s_copySource, "depthFragment");
    s_depthCopy = pmtlKeep(CreatePipeline("depth copy", imageVertex, depth, PMTL_FORMAT_R32F));
    s_frameCopy = pmtlKeep(CreatePipeline("frame copy", frameVertex, copy, PMTL_FORMAT_RGBA8));
    s_imageCopy = pmtlKeep(CreatePipeline("image copy", imageVertex, copy, PMTL_FORMAT_RGBA8));
    if(!s_depthCopy || !s_frameCopy || !s_imageCopy)
        return false;

    // without it only the *.spv passes are lost
    shar_glsl_program compiled;
    if(shar_glsl_compile("post-processing SPIR-V vertex", NULL, s_spirvVertexSource, NULL,
                         "#version 450\nvoid main()\n{\n}\n", &compiled))
    {
        id<MTLFunction> vertex[PASS_TARGETS];
        if(VertexFunctions("post-processing SPIR-V vertex", compiled.vertex, compiled.vertexWords, vertex))
            for(int t = 0; t < PASS_TARGETS; t++)
                s_spirvVertex[t] = pmtlKeep(vertex[t]);
    }
    shar_glsl_free(&compiled);
    return true;
}

static void CheckForChanges()
{
    if(s_state < 0)     // off (SHAR_POST=0) or not set up: nothing to load, and the passes cannot be built
        return;
    Uint32 now = SDL_GetTicks();
    if(s_state == 1 && now - s_lastCheck < 1000)
        return;
    s_lastCheck = now;
    if(s_state == 0)
    {
        const char* e = getenv("SHAR_POST");
        if(e && e[0] == '0')
        {
            s_state = -1;
            return;
        }
        if(!Setup())
        {
            fprintf(stderr, "PDDI: post-processing unavailable on Metal\n");
            s_state = -1;
            return;
        }
        pglShaderFolder(s_folder, sizeof(s_folder));
        s_state = 1;
        LoadConfig();
        return;
    }
    char folder[512];
    pglShaderFolder(folder, sizeof(folder));
    if(strcmp(folder, s_folder) != 0)       // another pack
    {
        snprintf(s_folder, sizeof(s_folder), "%s", folder);
        LoadConfig();
        return;
    }
    char path[600];
    snprintf(path, sizeof(path), "%s/post.ini", s_folder);
    if(FileTime(path) != s_iniTime || FxaaWanted() != s_fxaa)
    {
        LoadConfig();
        return;
    }
    for(int s = 0; s < PGL_POST_STAGES; s++)
    {
        for(int i = 0; i < s_passCount[s]; i++)
        {
            Pass& p = s_passes[s][i];
            char file[800];
            snprintf(file, sizeof(file), "%s/%s", s_folder, p.file);
            if(FileTime(file) != p.mtime)
            {
                BuildPass(p);
                fprintf(stderr, "PDDI: post-processing: reloaded %s%s\n", p.file, p.ok ? "" : " (failed)");
            }
        }
    }
}

//-----------------------------------------------------------------------------
// Running a stage
//-----------------------------------------------------------------------------

static void Invert(const float* m, float* out)
{
    float inv[16];
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    float det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if(det == 0.0f)
    {
        memset(out, 0, 16 * sizeof(float));
        out[0] = out[5] = out[10] = out[15] = 1.0f;
        return;
    }
    for(int i = 0; i < 16; i++)
        out[i] = inv[i] / det;
}

static bool Fit(pmtlImage& image, int w, int h, unsigned format)
{
    if(image.texture && image.width == w && image.height == h)
        return true;
    g_pmtl->Retire(image);
    return g_pmtl->CreateImage(w, h, 1, format, 1, PMTL_USAGE_TARGET | PMTL_USAGE_SAMPLED, &image);
}

// a pass of its own over the whole of target (the viewport and scissor a new encoder starts with): every pixel is
// written, so nothing is loaded
static id<MTLRenderCommandEncoder> BeginPass(id<MTLCommandBuffer> cmd, id<MTLTexture> target)
{
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    return [cmd renderCommandEncoderWithDescriptor:pass];
}

// one of the module's own passes (s_copySource): source drawn over target
static void Copy(id<MTLCommandBuffer> cmd, id<MTLRenderPipelineState> pipeline, id<MTLTexture> source,
                 id<MTLSamplerState> sampler, id<MTLTexture> target)
{
    if(!pipeline || !source || !target)
        return;
    id<MTLRenderCommandEncoder> encoder = BeginPass(cmd, target);
    [encoder setRenderPipelineState:pipeline];
    [encoder setFragmentTexture:source atIndex:COPY_BINDING];
    [encoder setFragmentSamplerState:sampler atIndex:COPY_BINDING];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
}

// one screen triangle into target (into: PASS_FRAME for the frame itself, stored top row first)
static void Draw(id<MTLCommandBuffer> cmd, Program& p, id<MTLTexture> target, int into, const float* block,
                 const pmtlTextureRef* textures, const pmtlSamplerRef* samplers)
{
    id<MTLRenderPipelineState> pipeline = p.pipeline[into];
    if(!pipeline || !target)
        return;
    pmtlBufferRef buffer = nil;
    size_t offset = 0;
    if(p.blockSize > 0)
    {
        // whole 16 bytes: the function's struct for the block may be padded to its alignment, and Metal wants all of
        // it inside the buffer
        size_t size = ((size_t)p.blockSize + 15) & ~(size_t)15;
        size_t align = g_pmtl->uniformAlignment;
        unsigned char* dst = (unsigned char*)g_pmtl->Transient(size, align < 16 ? 16 : align, &buffer, &offset);
        if(!dst)
            return;
        memset(dst, 0, size);
        static const int sizes[P_COUNT] = { 8, 4, 4, 4, 4, 64, 64 };
        static const int at[P_COUNT] = { 0, 2, 3, 4, 5, 6, 22 };   // in block[]
        for(int i = 0; i < P_COUNT; i++)
            if(p.offset[i] >= 0)
                memcpy(dst + p.offset[i], block + at[i], sizes[i]);
    }
    id<MTLRenderCommandEncoder> encoder = BeginPass(cmd, target);
    [encoder setRenderPipelineState:pipeline];
    if(buffer)
        [encoder setFragmentBuffer:buffer offset:offset atIndex:PMTL_BUFFER_BLOCK];
    for(int i = 0; i < SAMPLER_BINDINGS; i++)
    {
        if(p.binding[i] < 0 || !textures[i])
            continue;
        [encoder setFragmentTexture:textures[i] atIndex:p.binding[i]];
        [encoder setFragmentSamplerState:samplers[i] atIndex:p.binding[i]];
    }
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
}

static int ActivePasses(int stage, Pass** passes, bool& needDepth)
{
    int n = 0;
    needDepth = false;
    for(int i = 0; i < s_passCount[stage]; i++)
    {
        if(!s_passes[stage][i].ok)
            continue;
        passes[n++] = &s_passes[stage][i];
        needDepth |= s_passes[stage][i].usesDepth;
    }
    return n;
}

void pmtlPostRun(int stage, pmtlPipeline* pipeline)
{
    if(!g_pmtl)
        return;
    CheckForChanges();
    if(s_state != 1 || !g_pglUserShaders)
        return;
    Pass* passes[MAX_PASSES];
    bool needDepth = false;
    if(ActivePasses(stage, passes, needDepth) == 0)
        return;

    // the frame exists, resolved and with any clear still waiting for a pass in it; from here on the command buffer
    // takes this module's own passes
    id<MTLCommandBuffer> cmd = g_pmtl->Cmd();
    g_pmtl->ResolveTarget();
    g_pmtl->EndRendering();

    // anti-aliasing changed (the targets are made by now): passes with shar_depth_samples build for the new count
    for(int i = 0; i < s_passCount[stage]; i++)
    {
        Pass& p = s_passes[stage][i];
        if(p.wantsDepthSamples && p.depthSamples != g_pmtl->DepthSamples())
            BuildPass(p);
    }
    int n = ActivePasses(stage, passes, needDepth);
    if(n == 0)
        return;
    // sampled where it is: kept across the resolve, and no pass below attaches it
    pmtlTextureRef msDepth = nil;
    for(int i = 0; i < n; i++)
        if(passes[i]->program.binding[U_DEPTH_MS] >= 0)
            msDepth = g_pmtl->MultisampledDepth().texture;

    pmtlTarget& scene = g_pmtl->Scene();
    if(!scene.colour.texture || (needDepth && !scene.depth.texture))
        return;
    int w = scene.colour.width, h = scene.colour.height;
    if(!Fit(s_original, w, h, PMTL_FORMAT_RGBA8) || !Fit(s_pingPong[0], w, h, PMTL_FORMAT_RGBA8) ||
       !Fit(s_pingPong[1], w, h, PMTL_FORMAT_RGBA8) || (needDepth && !Fit(s_depth, w, h, PMTL_FORMAT_R32F)))
        return;

    // the frame so far, flipped into uOriginal
    Copy(cmd, s_frameCopy, scene.colour.texture, s_nearest, s_original.texture);

    float block[38];        // uResolution, uTime, uFrame, uNear, uFar, uProjection, uInverseProjection
    memset(block, 0, sizeof(block));
    pmtlTextureRef textures[SAMPLER_BINDINGS];
    pmtlSamplerRef samplers[SAMPLER_BINDINGS];
    if(needDepth)
        Copy(cmd, s_depthCopy, scene.depth.texture, s_nearest, s_depth.texture);

    float nearPlane = 0.0f, farPlane = 0.0f;
    const float* m = pipeline->GetProjection();
    if(m[11] == -1.0f && m[10] != 1.0f && m[10] != -1.0f)
    {
        nearPlane = m[14] / (m[10] - 1.0f);
        farPlane = m[14] / (m[10] + 1.0f);
    }
    static int s_frame = 0;
    s_frame++;
    block[2] = SDL_GetTicks() / 1000.0f;
    int frame = s_frame;
    memcpy(&block[3], &frame, 4);
    block[4] = nearPlane;
    block[5] = farPlane;
    memcpy(&block[6], m, 64);
    Invert(m, &block[22]);

    pmtlImage* input = &s_original;
    for(int i = 0; i < n; i++)
    {
        Pass& p = *passes[i];
        bool last = i == n - 1;
        pmtlImage* output = &s_pingPong[i & 1];
        int outW = w, outH = h;
        if(!last && p.scale < 1.0f)
        {
            outW = (int)(w * p.scale + 0.5f);
            outH = (int)(h * p.scale + 0.5f);
            outW = outW < 1 ? 1 : outW;
            outH = outH < 1 ? 1 : outH;
            if(!Fit(p.target, outW, outH, PMTL_FORMAT_RGBA8))
                return;
            output = &p.target;
        }
        if(last)
            output = &scene.colour;

        // a pass that begins an effect makes its input the effect's uOriginal
        if(p.beginsEffect && input != &s_original)
        {
            if(input->width == w && input->height == h)
            {
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                [blit copyFromTexture:input->texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(w, h, 1) toTexture:s_original.texture destinationSlice:0
                     destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                [blit endEncoding];
            }
            else
                Copy(cmd, s_imageCopy, input->texture, s_linear, s_original.texture);
        }

        for(int t = 0; t < SAMPLER_BINDINGS; t++)
        {
            textures[t] = nil;
            samplers[t] = nil;
        }
        textures[U_SCENE] = input->texture;
        textures[U_ORIGINAL] = s_original.texture;
        textures[U_DEPTH] = needDepth ? s_depth.texture : s_original.texture;
        textures[U_DEPTH_MS] = msDepth;
        samplers[U_SCENE] = samplers[U_ORIGINAL] = s_linear;
        samplers[U_DEPTH] = samplers[U_DEPTH_MS] = s_nearest;
        for(int t = 0; t < p.textureCount; t++)
        {
            pmtlImage& image = s_images[p.textureImage[t]].image;
            textures[U_TEXTURE0 + t] = image.texture ? image.texture : s_original.texture;
            samplers[U_TEXTURE0 + t] = s_linear;
        }
        block[0] = (float)outW;
        block[1] = (float)outH;
        Draw(cmd, p.program, output->texture, last ? PASS_FRAME : PASS_IMAGE, block, textures, samplers);
        input = output;
    }
    pipeline->Invalidate();     // the frame's draws bind everything again
}

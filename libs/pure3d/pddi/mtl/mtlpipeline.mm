// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer pipeline (see mtlpipeline.hpp; as vk/vkpipeline.cpp, the state handling follows
// glpipeline.cpp)
//=============================================================================

#include <pddi/mtl/mtlpipeline.hpp>
#include <pddi/mtl/mtltex.hpp>
#include <pddi/mtl/mtlsun.hpp>
#include <pddi/gl/glcustom.hpp>

#include <pddi/pdditype.hpp>
#include <shar_glslang.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const int kSamplerBindings = 4;     // bindings 1..4: the most samplers a program declares
static const int kSunBinding = 5;          // the sun's scene (PVK_SUN programs), then its caster table, masks, geometry,
                                            // baked map, then (10) the static world's scene: buffer indices here

static void Identity(float* m)
{
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

pmtlPipeline::pmtlPipeline()
{
    memset(this, 0, sizeof(*this));     // plain data and handles only
    frameWidth = frameHeight = 1.0f;
    Identity(projection);
    Identity(modelView);
    for(int i = 0; i < pmtlMaxLights; i++)
    {
        lights[i].atten[0] = 1.0f;
        lights[i].range = 1000000.0f;
    }
    ambient[0] = ambient[1] = ambient[2] = 0.2f;
    ambient[3] = 1.0f;
    fogEnd = 1.0f;
    material.alphaCompare = -1;
    material.custom = -1;
    current.normal[2] = 1.0f;
    current.colour[0] = current.colour[1] = current.colour[2] = current.colour[3] = 255;
    filterMode = PDDI_FILTER_BILINEAR;

    // GL's initial state
    state.depthTest = false;
    state.depthWrite = true;
    state.depthCompare = PDDI_COMPARE_LESS;
    state.stencilCompare = PDDI_COMPARE_ALWAYS;
    state.stencilMask = state.stencilWriteMask = 0xff;
    state.colourWrite = 0xf;
    state.blend = PDDI_BLEND_NONE;
    state.depthMax = 1.0f;
}

pmtlPipeline::~pmtlPipeline()
{
    free(streamVerts);
}

//-----------------------------------------------------------------------------
// Programs
//-----------------------------------------------------------------------------

// SPIR-V material shaders (shaders/README.md): a whole fragment stage written for Vulkan, fitted to the game's program
// by name: its inputs get the locations of the game's vertex outputs of the same name, its uniform block members the
// offsets of the game's uniforms (pglUniformNames), its samplers the game's bindings. Edited in place.
enum { SPV_OP_NAME = 5, SPV_OP_MEMBER_NAME = 6, SPV_OP_VARIABLE = 59, SPV_OP_DECORATE = 71, SPV_OP_MEMBER_DECORATE = 72 };
enum { SPV_LOCATION = 30, SPV_BINDING = 33, SPV_SET = 34, SPV_OFFSET = 35 };
enum { SPV_UNIFORM_CONSTANT = 0, SPV_INPUT = 1, SPV_UNIFORM = 2, SPV_OUTPUT = 3 };

struct SpirvModule
{
    const unsigned* words;
    size_t count;
    unsigned bound;
    const char** names;         // by id
    unsigned* storage;          // by id: a variable's storage class, ~0u for anything else
};

static bool ReadSpirv(SpirvModule& m, const unsigned* words, size_t count)
{
    memset(&m, 0, sizeof(m));
    if(count < 5 || words[0] != 0x07230203 || words[3] == 0 || words[3] > 0x100000)
        return false;
    m.words = words;
    m.count = count;
    m.bound = words[3];
    m.names = (const char**)calloc(m.bound, sizeof(const char*));
    m.storage = (unsigned*)malloc(m.bound * sizeof(unsigned));
    if(!m.names || !m.storage)
        return false;
    memset(m.storage, 0xff, m.bound * sizeof(unsigned));
    for(size_t i = 5; i < count;)
    {
        unsigned op = words[i] & 0xffff, length = words[i] >> 16;
        if(length == 0 || i + length > count)
            return false;
        if(op == SPV_OP_NAME && length >= 3 && words[i + 1] < m.bound)
            m.names[words[i + 1]] = (const char*)&words[i + 2];
        if(op == SPV_OP_VARIABLE && length >= 4 && words[i + 2] < m.bound)
            m.storage[words[i + 2]] = words[i + 3];
        i += length;
    }
    return true;
}

static void FreeSpirv(SpirvModule& m)
{
    free(m.names);
    free(m.storage);
}

static const char* MemberName(const SpirvModule& m, unsigned type, unsigned member)
{
    for(size_t i = 5; i < m.count; i += m.words[i] >> 16)
    {
        const unsigned* w = &m.words[i];
        if((w[0] & 0xffff) == SPV_OP_MEMBER_NAME && (w[0] >> 16) >= 4 && w[1] == type && w[2] == member)
            return (const char*)&w[3];
    }
    return NULL;
}

// the location the vertex stage gives its output called name, -1 if it has none
static int OutputLocation(const SpirvModule& vertex, const char* name)
{
    for(size_t i = 5; i < vertex.count; i += vertex.words[i] >> 16)
    {
        const unsigned* w = &vertex.words[i];
        if((w[0] & 0xffff) == SPV_OP_DECORATE && (w[0] >> 16) >= 4 && w[2] == SPV_LOCATION && w[1] < vertex.bound &&
           vertex.storage[w[1]] == SPV_OUTPUT && vertex.names[w[1]] && strcmp(vertex.names[w[1]], name) == 0)
            return (int)w[3];
    }
    return -1;
}

bool pmtlPipeline::FitSpirv(unsigned* words, size_t count, const unsigned* vertexWords, size_t vertexCount,
                           const Program& p, const char* name)
{
    SpirvModule m, vertex;
    bool ok = ReadSpirv(m, words, count) && ReadSpirv(vertex, vertexWords, vertexCount);
    if(!ok)
        fprintf(stderr, "PDDI: %s: not SPIR-V, or damaged\n", name);
    bool fragmentMain = false;
    for(size_t i = 5; ok && i < count; i += words[i] >> 16)
    {
        unsigned* w = &words[i];
        unsigned op = w[0] & 0xffff, length = w[0] >> 16;
        if(op == 15 && length >= 4 && w[1] == 4 && strcmp((const char*)&w[3], "main") == 0)
            fragmentMain = true;                                // OpEntryPoint Fragment ... "main"
        if(op == SPV_OP_DECORATE && length >= 4 && w[1] < m.bound)
        {
            const char* n = m.names[w[1]] ? m.names[w[1]] : "?";
            unsigned storage = m.storage[w[1]];
            if(w[2] == SPV_SET)
                w[3] = 0;
            else if(w[2] == SPV_LOCATION && storage == SPV_INPUT)
            {
                int location = OutputLocation(vertex, n);
                if(location < 0)
                {
                    fprintf(stderr, "PDDI: %s: input %s is not one the game passes (names kept? see shaders/README.md)\n",
                            name, n);
                    ok = false;
                }
                w[3] = (unsigned)location;
            }
            else if(w[2] == SPV_BINDING && storage == SPV_UNIFORM)
                w[3] = 0;                                       // the game's block
            else if(w[2] == SPV_BINDING && storage == SPV_UNIFORM_CONSTANT)
            {
                int binding = strcmp(n, "uTexture") == 0 ? p.binding[SAMPLER_TEXTURE] :
                              strcmp(n, "uReflection") == 0 ? p.binding[SAMPLER_REFLECTION] : -1;
                if(binding < 0)
                {
                    fprintf(stderr, "PDDI: %s: sampler %s is not one the game binds (uTexture, uReflection)\n", name, n);
                    ok = false;
                }
                w[3] = (unsigned)binding;
            }
        }
        if(op == SPV_OP_MEMBER_DECORATE && length >= 5 && w[3] == SPV_OFFSET)
        {
            const char* n = MemberName(m, w[1], w[2]);
            int offset = -1;
            for(int u = 0; u < U_COUNT && n; u++)
                if(strcmp(n, pglUniformNames[u]) == 0)
                    offset = p.offset[u];
            if(offset < 0)
            {
                fprintf(stderr, "PDDI: %s: uniform %s is not in the game's material block\n", name, n ? n : "?");
                ok = false;
            }
            w[4] = (unsigned)offset;
        }
    }
    if(ok && !fragmentMain)
    {
        fprintf(stderr, "PDDI: %s has no fragment entry point \"main\"\n", name);
        ok = false;
    }
    FreeSpirv(m);
    FreeSpirv(vertex);
    return ok;
}

static char* Join(const char** parts)
{
    size_t size = 1;
    for(int i = 0; parts[i]; i++)
        size += strlen(parts[i]);
    char* s = (char*)malloc(size);
    if(!s)
        return NULL;
    s[0] = 0;
    for(int i = 0; parts[i]; i++)
        strcat(s, parts[i]);
    return s;
}


// The split pass's fragment stage (mtlcore.hpp SunSplit): glshaders.cpp's sun code (PMTL_MASK) on a receiver read
// from the targets. One receiver a pixel: the first sample that has one (an edge against the sky, the HUD: not
// sample 0's "none"); what full sun adds is the samples' mean. Its face and kind are packed in w (glshaders.cpp).
static const char* const kMaskMain =
    "\n"
    "layout(binding = 11) uniform sampler2DMS uMaskGeo;\n"
    "layout(binding = 12) uniform sampler2DMS uMaskSun;\n"
    "void main()\n"
    "{\n"
    "    ivec2 p = ivec2(gl_FragCoord.xy);\n"
    "    int samples = textureSamples(uMaskGeo);\n"
    "    vec3 q = vec3(0.0);\n"
    "    vec4 g = vec4(0.0);\n"
    "    for(int i = 0; i < samples; i++)\n"
    "    {\n"
    "        q += texelFetch(uMaskSun, p, i).rgb;\n"
    "        if(g.w < 0.5)\n"
    "            g = texelFetch(uMaskGeo, p, i);\n"
    "    }\n"
    "    q /= float(samples);\n"
    "    float lit = 1.0;\n"
    "    if(g.w >= 0.5 && q != vec3(0.0))\n"
    "    {\n"
    "        vSunOffset = g.xyz;\n"
    "        vSunNormal = vec3(0.0);\n"
    "        float w = g.w - 1.0;\n"
    "        float lit2 = floor(w / 4194304.0);\n"
    "        w -= lit2 * 4194304.0;\n"
    "        vec2 e = vec2(floor(w / 2048.0), mod(w, 2048.0)) / 2047.0 * 2.0 - 1.0;\n"
    "        vec3 f = vec3(e, 1.0 - abs(e.x) - abs(e.y));\n"
    "        if(f.z < 0.0)\n"
    "            f.xy = (1.0 - abs(f.yx)) * vec2(f.x >= 0.0 ? 1.0 : -1.0, f.y >= 0.0 ? 1.0 : -1.0);\n"
    "        gMaskFace = f;\n"
    "        gMaskKind = lit2 > 0.5 ? 2.0 : 1.0;\n"
    "        lit = SunShade(vec3(1.0)).x;\n"
    "    }\n"
    "    fragColour = vec4(q * lit, 0.0);\n"
    "}\n";

static const char s_maskVertexSource[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct MaskOut { float4 position [[position]]; };\n"
    "vertex MaskOut maskVertex(uint vid [[vertex_id]])\n"
    "{\n"
    "    MaskOut o;\n"
    "    o.position = float4(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0, 0.0, 1.0);\n"
    "    return o;\n"
    "}\n";

static bool s_maskBuild = false;    // BuildProgram is making the split pass's program

bool pmtlPipeline::SunInline() const
{
    return pmtlSunRays() && !g_pmtl->SunSplit();
}

static void SplitPass(void* arg, void* encoder)
{
    ((pmtlPipeline*)arg)->SunMask(encoder);
}

// the sun added to the resolved colour: one pass over the screen (pmtlCore::ResolveTarget)
void pmtlPipeline::SunMask(void* encoderPointer)
{
    id<MTLRenderCommandEncoder> encoder = (__bridge id<MTLRenderCommandEncoder>)encoderPointer;
    if(!mask.built)
    {
        s_maskBuild = true;
        bool ok = BuildProgram(mask, "sun split", pglProgramSources[0].header, kMaskMain, false, NULL, NULL);
        s_maskBuild = false;
        if(!ok)
        {
            static bool s_reported = false;
            if(!s_reported)
                fprintf(stderr, "PDDI: the sun's split pass does not build\n");
            s_reported = true;
            return;
        }
        mask.built = true;
    }
    if(!maskPipeline)
    {
        if(!maskVertex)
            maskVertex = pmtlKeep(g_pmtl->NewFunctionFromSource("sun split", s_maskVertexSource, "maskVertex"));
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = maskVertex;
        d.fragmentFunction = mask.fragment;
        MTLRenderPipelineColorAttachmentDescriptor* attachment = d.colorAttachments[0];
        attachment.pixelFormat = (MTLPixelFormat)PMTL_FORMAT_RGBA8;
        attachment.blendingEnabled = YES;
        attachment.sourceRGBBlendFactor = attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
        attachment.destinationRGBBlendFactor = attachment.destinationAlphaBlendFactor = MTLBlendFactorOne;
        attachment.writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue;
        NSError* error = nil;
        maskPipeline = pmtlKeep([g_pmtl->Device() newRenderPipelineStateWithDescriptor:d error:&error]);
        if(!maskPipeline)
        {
            static bool s_reported = false;
            if(!s_reported)
                fprintf(stderr, "PDDI: the sun's split pass not made: %s\n",
                        error ? [[error localizedDescription] UTF8String] : "");
            s_reported = true;
            return;
        }
    }
    pmtlImage& geo = g_pmtl->SplitGeo();
    pmtlImage& sun = g_pmtl->SplitSun();
    id<MTLAccelerationStructure> sunScene = pmtlSunScene();
    id<MTLAccelerationStructure> sunWorld = pmtlSunWorldScene();
    pmtlBufferRef sunBuffers[4] = { nil, nil, nil, nil };
    if(!geo.texture || !sun.texture || !sunScene || !sunWorld || !pmtlSunBuffers(sunBuffers))
        return;

    Program& p = mask;
    UploadUniforms(p);
    // the world's camera, not the last one set (the HUD's)
    if(p.offset[U_EYETOWORLD] >= 0 && memcmp(p.block + p.offset[U_EYETOWORLD], pmtlSunWorldEye(), 64) != 0)
        SetFloats(p, U_EYETOWORLD, pmtlSunWorldEye(), 1, 16);
    size_t size = p.blockSize > 0 ? ((size_t)p.blockSize + 15) & ~(size_t)15 : 16;
    size_t align = g_pmtl->uniformAlignment < 16 ? 16 : g_pmtl->uniformAlignment;
    pmtlBufferRef blockBuffer = nil;
    size_t blockOffset = 0;
    unsigned char* dst = (unsigned char*)g_pmtl->Transient(size, align, &blockBuffer, &blockOffset);
    if(!dst)
        return;
    memcpy(dst, p.block, p.blockSize);
    memset(dst + p.blockSize, 0, size - p.blockSize);
    p.sunVersion = pmtlSunVersion() - 1;    // (the block is copied here every time; the eye set again next time)

    [encoder setRenderPipelineState:maskPipeline];
    [encoder setFragmentBuffer:blockBuffer offset:blockOffset atIndex:PMTL_BUFFER_BLOCK];
    pmtlSunUse(encoder);
    [encoder setFragmentAccelerationStructure:sunScene atBufferIndex:kSunBinding];
    [encoder setFragmentAccelerationStructure:sunWorld atBufferIndex:kSunBinding + 5];
    for(int i = 0; i < 4; i++)
        if(sunBuffers[i])
            [encoder setFragmentBuffer:sunBuffers[i] offset:0 atIndex:kSunBinding + 1 + i];
    [encoder setFragmentTexture:geo.texture atIndex:11];
    [encoder setFragmentTexture:sun.texture atIndex:12];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

// spirvFragment: a SPIR-V material's fragment stage, used instead of the compiled one (fitted to it, FitSpirv)
bool pmtlPipeline::BuildProgram(Program& p, const char* name, const char* header, const char* fragmentBody, bool custom,
                               const char* fragmentHeader, const char* vertexBody, const unsigned* spirvFragment,
                               size_t spirvWords)
{
    const char* vertexParts[] = { pglVertexDeclarations, vertexBody ? "#line 1\n" : "", vertexBody ? vertexBody : "",
                                  vertexBody ? "\n" : "", pglVertexMain, NULL };
    const char* fragmentParts[] = { pglFragmentPrelude, custom ? "#line 1\n" : "", fragmentBody,
                                    custom ? pglCustomFragmentMain : "", NULL };
    // the built-in programs with the sun (vksun.hpp): GLSL 4.60 for ray queries, the same source otherwise
    static const char* const kVersion330 = "#version 330 core\n";
    static const char* const kSunHeader = "#version 460 core\n#extension GL_EXT_ray_query : require\n#define PVK_SUN 1\n"
                                          "#define PVK_SUN_RAYS 1\n";
    // subgroup quads (pmtlCore::quadFragment): the sun's probe rays shared by each 2x2 block of pixels
    static const char* const kSunQuadHeader = "#version 460 core\n#extension GL_EXT_ray_query : require\n"
                                              "#extension GL_KHR_shader_subgroup_basic : require\n"
                                              "#extension GL_KHR_shader_subgroup_quad : require\n"
                                              "#define PVK_SUN 1\n#define PVK_SUN_RAYS 1\n#define PVK_SUN_QUAD 1\n";
    // no ray queries on the device: the baked map alone (low)
    static const char* const kSunMapHeader = "#version 460 core\n#define PVK_SUN 1\n";
    // custom GLSL materials too (pglCustomFragmentMain shades ShadeMaterial's colour); not SPIR-V ones (the user's
    // fragment module has no sun)
    if(!fragmentHeader)
        fragmentHeader = header;
    bool sun = !spirvFragment && pmtlSunReady() && strncmp(header, kVersion330, strlen(kVersion330)) == 0 &&
               strncmp(fragmentHeader, kVersion330, strlen(kVersion330)) == 0;
    const char* sunHeader = s_maskBuild ? kSunHeader : !SunInline() ? kSunMapHeader :
                            g_pmtl->quadFragment ? kSunQuadHeader : kSunHeader;
    const char* headerParts[] = { sun ? sunHeader : header,
                                  sun ? header + strlen(kVersion330) : "",
                                  s_maskBuild ? "#define PVK 1\n#define PMTL 1\n#define PMTL_MASK 1\n" : "#define PVK 1\n#define PMTL 1\n", NULL };
    const char* fragmentHeaderParts[] = { sun ? sunHeader : fragmentHeader,
                                          sun ? fragmentHeader + strlen(kVersion330) : "",
                                          s_maskBuild ? "#define PVK 1\n#define PMTL 1\n#define PMTL_MASK 1\n" : "#define PVK 1\n#define PMTL 1\n", NULL };
    char* vertex = Join(vertexParts);
    char* fragment = Join(fragmentParts);
    char* vh = Join(headerParts);
    char* fh = Join(fragmentHeaderParts);
    shar_glsl_program compiled;
    bool ok = vertex && fragment && vh && fh && shar_glsl_compile(name, vh, vertex, fh, fragment, &compiled);
    // the same fragment program without the alpha test's discards (fragmentSolid): the prelude's FinishFragment only,
    // a custom material's own stay
    shar_glsl_program solid;
    bool solidOk = false;
    if(ok && !spirvFragment && !s_maskBuild)
    {
        const char* solidParts[] = { "#define discard\n", pglFragmentPrelude, "#undef discard\n", custom ? "#line 1\n" : "",
                                     fragmentBody, custom ? pglCustomFragmentMain : "", NULL };
        char* solidFragment = Join(solidParts);
        solidOk = solidFragment && shar_glsl_compile(name, vh, vertex, fh, solidFragment, &solid);
        free(solidFragment);
        if(solidOk && solid.blockSize != compiled.blockSize)
        {
            shar_glsl_free(&solid);
            solidOk = false;
        }
    }
    free(vertex);
    free(fragment);
    free(vh);
    free(fh);
    if(!ok)
    {
        fprintf(stderr, "PDDI: %s program does not build:\n%s\n", name, compiled.log ? compiled.log : "");
        shar_glsl_free(&compiled);
        return false;
    }

    memset(&p, 0, sizeof(p));
    p.blockSize = compiled.blockSize;
    for(int u = 0; u < U_COUNT; u++)
        p.offset[u] = -1;
    for(int s = 0; s < SAMPLER_COUNT; s++)
        p.binding[s] = -1;
    for(int i = 0; i < compiled.uniformCount; i++)
    {
        const shar_glsl_uniform& cu = compiled.uniforms[i];
        if(strcmp(cu.name, "uTexture") == 0)
            p.binding[SAMPLER_TEXTURE] = cu.binding;
        else if(strcmp(cu.name, "uReflection") == 0)
            p.binding[SAMPLER_REFLECTION] = cu.binding;
        else if(strcmp(cu.name, "uScreen") == 0)
            p.binding[SAMPLER_SCREEN] = cu.binding;
        if(cu.offset < 0)
            continue;
        for(int u = 0; u < U_COUNT; u++)
        {
            if(strcmp(cu.name, pglUniformNames[u]) == 0)
            {
                p.offset[u] = cu.offset;
                p.stride[u] = cu.arraySize > 1 ? cu.arrayStride : 0;
                p.glType[u] = cu.glType;
            }
        }
    }
    for(int s = 0; s < SAMPLER_COUNT; s++)
    {
        if(p.binding[s] > kSamplerBindings)
        {
            fprintf(stderr, "PDDI: %s: sampler binding %d past the layout's\n", name, p.binding[s]);
            ok = false;
        }
    }
    if(ok)
    {
        // the same position from every program (multi-pass draws); the point size only where points are drawn
        shar_msl_options options;
        memset(&options, 0, sizeof(options));
        options.invariantPosition = 1;
        p.vertex = pmtlKeep(g_pmtl->NewFunction(name, compiled.vertex, compiled.vertexWords, 0, &options, NULL));
        options.pointSize = 1;
        p.vertexPoints = pmtlKeep(g_pmtl->NewFunction(name, compiled.vertex, compiled.vertexWords, 0, &options, NULL));
        if(spirvFragment)
        {
            unsigned* fitted = (unsigned*)malloc(spirvWords * sizeof(unsigned));
            ok = fitted != NULL;
            if(ok)
            {
                memcpy(fitted, spirvFragment, spirvWords * sizeof(unsigned));
                ok = FitSpirv(fitted, spirvWords, compiled.vertex, compiled.vertexWords, p, name);
                if(ok)
                    p.fragment = pmtlKeep(g_pmtl->NewFunction(name, fitted, spirvWords, 1, NULL, NULL));
            }
            free(fitted);
        }
        else
            p.fragment = pmtlKeep(g_pmtl->NewFunction(name, compiled.fragment, compiled.fragmentWords, 1, NULL, NULL));
        if(solidOk)
            p.fragmentSolid = pmtlKeep(g_pmtl->NewFunction(name, solid.fragment, solid.fragmentWords, 1, NULL, NULL));
    }
    if(solidOk)
        shar_glsl_free(&solid);
    shar_glsl_free(&compiled);
    if(!ok || !p.vertex || !p.vertexPoints || !p.fragment)
    {
        ReleaseProgram(p);
        return false;
    }
    p.block = (unsigned char*)calloc(p.blockSize > 0 ? p.blockSize : 16, 1);
    p.blockChanged = true;
    for(int g = 0; g < GROUP_COUNT; g++)
        p.uploaded[g] = version[g] - 1;
    p.timeFrame = frameCount - 1;
    p.sun = sun;
    p.built = true;
    return true;
}

void pmtlPipeline::ReleaseProgram(Program& p)
{
    // pipeline states made from them keep them alive themselves
    pmtlDrop(p.vertex);
    pmtlDrop(p.vertexPoints);
    pmtlDrop(p.fragment);
    pmtlDrop(p.fragmentSolid);
    free(p.block);
    free(p.customName);
    free(p.customSource);
    memset(&p, 0, sizeof(p));
}

// The sun's programs hold ray tracing code only while Shadows is High (pmtlSunRays): Apple GPUs run a fragment
// function that has any, traced or not, for every sample of a multisampled target (measured on an M4: 4x the
// shading at 4x), and Low would pay for it too. So a change of that setting builds them again, and every pipeline
// state with them (retired: frames in flight may use them).
void pmtlPipeline::RebuildSunPrograms()
{
    for(int i = 0; i < pipelineCapacity; i++)
    {
        g_pmtl->RetireObject(pipelines[i].pipeline);
        pipelines[i].pipeline = nil;
        pipelines[i].key = 0;
    }
    pipelineCount = 0;
    for(int i = 0; i < PGL_PROGRAM_COUNT; i++)
    {
        ReleaseProgram(programs[i]);
        if(!BuildProgram(programs[i], pglProgramSources[i].name, pglProgramSources[i].header, pglFragmentMain, false,
                         NULL, NULL))
            fprintf(stderr, "PDDI: cannot build %s again\n", pglProgramSources[i].name);
    }
    for(int i = 0; i < customCount; i++)
    {
        Program& p = programs[PGL_PROGRAM_COUNT + i];
        if(!p.customSource)
            continue;       // SPIR-V: no sun in it
        char* name = p.customName;
        char* source = p.customSource;
        p.customName = p.customSource = NULL;
        ReleaseProgram(p);
        if(!BuildCustom(p, name, source))
            fprintf(stderr, "PDDI: cannot build %s again\n", name);
        free(name);
        free(source);
    }
    boundPipeline = nil;
    Invalidate();
    for(int g = 0; g < GROUP_COUNT; g++)
        Changed(g);
}

bool pmtlPipeline::Init()
{
    if(ready)
        return true;
    if(@available(macOS 14.0, *))
    {
    }
    else
    {
        fprintf(stderr, "PDDI: the Metal renderer needs macOS 14 (vertex strides given with each draw)\n");
        return false;
    }
    pmtlSunPrepare();    // made now: without it the programs are built without the sun
    sunRays = SunInline();
    g_pmtl->SetSplitPass(SplitPass, this);
    pmtlSunSetProjectionSource(projection);
    for(int i = 0; i < PGL_PROGRAM_COUNT; i++)
    {
        if(!BuildProgram(programs[i], pglProgramSources[i].name, pglProgramSources[i].header, pglFragmentMain, false,
                         NULL, NULL))
            return false;
    }

    pipelineCapacity = 1024;
    pipelines = (CachedPipeline*)calloc(pipelineCapacity, sizeof(CachedPipeline));

    // a white texel for samplers without a texture (shaders test uTextured, but Metal wants every texture a
    // function declares)
    if(!g_pmtl->CreateImage(1, 1, 1, PMTL_FORMAT_RGBA8, 1, PMTL_USAGE_SAMPLED, &white))
        return false;
    pmtlBufferRef staging = nil;
    size_t stagingOffset = 0;
    void* texel = g_pmtl->Transient(4, 4, &staging, &stagingOffset);
    if(!texel)
        return false;
    memset(texel, 0xff, 4);
    [g_pmtl->UploadBlit() copyFromBuffer:staging
                            sourceOffset:stagingOffset
                       sourceBytesPerRow:4
                     sourceBytesPerImage:4
                              sourceSize:MTLSizeMake(1, 1, 1)
                               toTexture:white.texture
                        destinationSlice:0
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
    whiteSampler = GetSampler(PDDI_FILTER_NONE, PDDI_UV_CLAMP, false);

    WarmUp();
    ready = true;
    return true;
}

void pmtlPipeline::Shutdown()
{
    if(!g_pmtl || !ready)
        return;
    g_pmtl->WaitIdle();
    for(int i = 0; i < pipelineCapacity; i++)
        pmtlDrop(pipelines[i].pipeline);
    free(pipelines);
    pipelines = NULL;
    pipelineCount = 0;
    free(knownKeys);
    knownKeys = NULL;
    knownCount = knownCapacity = 0;
    for(int i = 0; i < depthStencilCount; i++)
        pmtlDrop(depthStencils[i].state);
    depthStencilCount = 0;
    for(int i = 0; i < samplerCount; i++)
        pmtlDrop(samplers[i].sampler);
    samplerCount = 0;
    whiteSampler = nil;
    for(int i = 0; i < PGL_PROGRAM_COUNT + customCount; i++)
        ReleaseProgram(programs[i]);
    customCount = 0;
    if(mask.built)
        ReleaseProgram(mask);
    mask.built = false;
    pmtlDrop(maskVertex);
    pmtlDrop(maskPipeline);
    maskVertex = nil;
    maskPipeline = nil;
    g_pmtl->SetSplitPass(NULL, NULL);
    g_pmtl->DestroyNow(white);
    g_pmtl->DestroyNow(screen);
    ready = false;
}

static int CullDirective(const char* source)
{
    const char* p = strstr(source, "#pragma shar_cull");
    if(!p)
        return PMTL_CULL_GAME;
    p += strlen("#pragma shar_cull");
    while(*p == ' ' || *p == '\t')
        p++;
    return strncmp(p, "none", 4) == 0 ? PMTL_CULL_NONE : PMTL_CULL_GAME;
}

bool pmtlPipeline::BuildCustom(Program& p, const char* name, const char* source)
{
    bool vertexPart = strstr(source, "MaterialVertex") != NULL;
    char vertexHeader[160], fragmentHeader[160];
    snprintf(vertexHeader, sizeof(vertexHeader),
             "#version 330 core\n#define REFLECTION 1\n#define REFRACTION 0\n#define CUSTOM 1\n#define MATERIAL_VERTEX %d\n#define VERTEX_STAGE 1\n",
             vertexPart ? 1 : 0);
    snprintf(fragmentHeader, sizeof(fragmentHeader),
             "#version 330 core\n#define REFLECTION 1\n#define REFRACTION 0\n#define CUSTOM 1\n#define FRAGMENT_STAGE 1\n");
    if(!BuildProgram(p, name, vertexHeader, source, true, fragmentHeader, vertexPart ? source : NULL))
        return false;
    p.cull = CullDirective(source);
    p.customName = strdup(name);
    p.customSource = strdup(source);
    return true;
}

int pmtlPipeline::BuildCustomProgram(const char* name, const char* source)
{
    if(!ready || customCount == pmtlMaxCustomPrograms)
        return -1;
    if(!BuildCustom(programs[PGL_PROGRAM_COUNT + customCount], name, source))
        return -1;
    return customCount++;
}

// the game's custom program (its vertex stage, uniform block, bindings) with the SPIR-V as the fragment stage
int pmtlPipeline::BuildCustomSpirv(const char* name, const unsigned* words, size_t count, const char* pragmas)
{
    if(!ready || customCount == pmtlMaxCustomPrograms)
        return -1;
    Program& p = programs[PGL_PROGRAM_COUNT + customCount];
    static const char* header =
        "#version 330 core\n#define REFLECTION 1\n#define REFRACTION 0\n#define CUSTOM 1\n#define MATERIAL_VERTEX 0\n";
    if(!BuildProgram(p, name, header, "vec4 ShadeMaterial()\n{\n    return StandardColour();\n}\n", true, NULL, NULL,
                     words, count))
        return -1;
    p.cull = CullDirective(pragmas);
    return customCount++;
}

int pmtlPipeline::CustomCull(int slot) const
{
    return slot >= 0 && slot < customCount ? programs[PGL_PROGRAM_COUNT + slot].cull : PMTL_CULL_GAME;
}

// with the pipelines made from them (retired: frames in flight may use them)
void pmtlPipeline::ReleaseCustomPrograms()
{
    if(!customCount)
        return;
    for(int i = 0; i < pipelineCapacity; i++)
    {
        if(pipelines[i].pipeline && (int)(pipelines[i].key & 63) >= PGL_PROGRAM_COUNT)
        {
            g_pmtl->RetireObject(pipelines[i].pipeline);
            pipelines[i].pipeline = nil;
            pipelines[i].key = 0;
            pipelineCount--;
        }
    }
    // the table is open-addressed: rehash what is left so lookups still find it
    CachedPipeline* old = pipelines;
    pipelines = (CachedPipeline*)calloc(pipelineCapacity, sizeof(CachedPipeline));
    for(int i = 0; i < pipelineCapacity; i++)
    {
        if(!old[i].pipeline)
            continue;
        unsigned h = (old[i].key * 2654435761u) % pipelineCapacity;
        while(pipelines[h].pipeline)
            h = (h + 1) % pipelineCapacity;
        pipelines[h] = old[i];
    }
    free(old);
    for(int i = 0; i < customCount; i++)
        ReleaseProgram(programs[PGL_PROGRAM_COUNT + i]);
    customCount = 0;
    boundPipeline = nil;
    material.custom = -1;
    Changed(GROUP_MATERIAL);
}

// glcustom.cpp builds through this (pmtlPipeline is plain data: no virtual functions of its own)
class pmtlCustomTarget : public pglCustomTarget
{
public:
    pmtlPipeline* pipeline;
    int BuildCustomProgram(const char* name, const char* source) { return pipeline->BuildCustomProgram(name, source); }
    int BuildCustomSpirv(const char* name, const unsigned* words, size_t count, const char* pragmas)
    {
        return pipeline->BuildCustomSpirv(name, words, count, pragmas);
    }
    void ReleaseCustomPrograms() { pipeline->ReleaseCustomPrograms(); }
};

void pmtlCustomUpdate(pmtlPipeline* pipeline)
{
    static pmtlCustomTarget s_target;
    s_target.pipeline = pipeline;
    pglCustomUpdate(&s_target);
}

//-----------------------------------------------------------------------------
// State (as glpipeline.cpp)
//-----------------------------------------------------------------------------

void pmtlPipeline::NewFrame(int width, int height)
{
    if(ready && SunInline() != sunRays)
    {
        sunRays = SunInline();
        RebuildSunPrograms();
    }
    frameCount++;
    frameTime = SDL_GetTicks() / 1000.0f;
    frameWidth = (float)width;
    frameHeight = (float)height;
}

void pmtlPipeline::SetProjection(const float* m)
{
    if(memcmp(projection, m, sizeof(projection)) == 0)
        return;
    memcpy(projection, m, sizeof(projection));
    Changed(GROUP_MATRICES);
}

void pmtlPipeline::SetModelView(const float* m)
{
    if(memcmp(modelView, m, sizeof(modelView)) == 0)
        return;
    memcpy(modelView, m, sizeof(modelView));
    Changed(GROUP_MATRICES);
}

void pmtlPipeline::LoadIdentity()
{
    Identity(projection);
    Identity(modelView);
    Changed(GROUP_MATRICES);
}

void pmtlPipeline::SetLight(int i, bool enabled, const float* p, const float* colour, float attenA, float attenB,
                           float attenC, float range)
{
    if(i < 0 || i >= pmtlMaxLights)
        return;
    Light& l = lights[i];
    l.enabled = enabled;
    for(int r = 0; r < 4; r++)
        l.position[r] = modelView[r] * p[0] + modelView[4 + r] * p[1] + modelView[8 + r] * p[2] + modelView[12 + r] * p[3];
    memcpy(l.colour, colour, sizeof(l.colour));
    l.atten[0] = attenA;
    l.atten[1] = attenB;
    l.atten[2] = attenC;
    l.range = range;
    Changed(GROUP_LIGHTS);
    if(enabled && p[3] == 0.0f && pmtlSunReady())
        pmtlSunNoteLight(l.position, colour);
}

void pmtlPipeline::SetAmbient(const float* colour)
{
    memcpy(ambient, colour, sizeof(ambient));
    Changed(GROUP_LIGHTS);
}

void pmtlPipeline::EnableFog(bool enable)
{
    fogEnabled = enable;
    Changed(GROUP_FOG);
}

void pmtlPipeline::SetFog(const float* colour, float start, float end)
{
    memcpy(fogColour, colour, sizeof(fogColour));
    fogStart = start;
    fogEnd = end;
    Changed(GROUP_FOG);
}

void pmtlPipeline::SetMaterial(const Material& m)
{
    if(memcmp(&material, &m, sizeof(material)) == 0)
        return;
    material = m;
    Changed(GROUP_MATERIAL);
}

void pmtlPipeline::SetTextures(pmtlTexture* base, pmtlTexture* refl, int filter, int uv)
{
    texture = base;
    reflection = refl;
    filterMode = filter;
    uvMode = uv;
}

void pmtlPipeline::SetTextureFiltering(bool mipmaps, float anisotropy)
{
    float value = mipmaps ? (anisotropy < 1.0f ? 1.0f : anisotropy) : 0.0f;
    if(value == mipAlpha)
        return;
    mipAlpha = value;
    Changed(GROUP_MATERIAL);
}

bool pmtlPipeline::AlphaToCoverage() const
{
    static int s_allowed = -1;      // SHAR_ALPHA_TO_COVERAGE=0: plain alpha test even with MSAA
    if(s_allowed < 0)
    {
        const char* e = getenv("SHAR_ALPHA_TO_COVERAGE");
        s_allowed = !(e && e[0] == '0');
    }
    return s_allowed && g_pmtl->ActiveSamples() > 1 && !material.blended &&
           (material.alphaCompare == 4 || material.alphaCompare == 5);
}

void pmtlPipeline::SetFloats(Program& p, int u, const float* v, int count, int components)
{
    if(p.offset[u] < 0)
        return;
    int stride = p.stride[u] ? p.stride[u] : components * 4;
    for(int i = 0; i < count; i++)
        memcpy(p.block + p.offset[u] + i * stride, v + i * components, components * 4);
    p.blockChanged = true;
}

void pmtlPipeline::SetInt(Program& p, int u, int v)
{
    if(p.offset[u] < 0)
        return;
    memcpy(p.block + p.offset[u], &v, 4);
    p.blockChanged = true;
}

void pmtlPipeline::UploadUniforms(Program& p)
{
    if(p.uploaded[GROUP_MATRICES] != version[GROUP_MATRICES])
    {
        SetFloats(p, U_PROJECTION, projection, 1, 16);
        SetFloats(p, U_MODELVIEW, modelView, 1, 16);
        const float* a0 = &modelView[0];
        const float* a1 = &modelView[4];
        const float* a2 = &modelView[8];
        float n[9];
        n[0] = a1[1] * a2[2] - a1[2] * a2[1];
        n[1] = a1[2] * a2[0] - a1[0] * a2[2];
        n[2] = a1[0] * a2[1] - a1[1] * a2[0];
        n[3] = a2[1] * a0[2] - a2[2] * a0[1];
        n[4] = a2[2] * a0[0] - a2[0] * a0[2];
        n[5] = a2[0] * a0[1] - a2[1] * a0[0];
        n[6] = a0[1] * a1[2] - a0[2] * a1[1];
        n[7] = a0[2] * a1[0] - a0[0] * a1[2];
        n[8] = a0[0] * a1[1] - a0[1] * a1[0];
        float det = a0[0] * n[0] + a0[1] * n[1] + a0[2] * n[2];
        if(det != 0.0f)
        {
            for(int i = 0; i < 9; i++)
                n[i] /= det;
        }
        // std140 mat3: three columns, each padded to a vec4
        if(p.offset[U_NORMALMATRIX] >= 0)
        {
            for(int c = 0; c < 3; c++)
                memcpy(p.block + p.offset[U_NORMALMATRIX] + c * 16, &n[c * 3], 12);
            p.blockChanged = true;
        }
        p.uploaded[GROUP_MATRICES] = version[GROUP_MATRICES];
    }

    if(p.uploaded[GROUP_LIGHTS] != version[GROUP_LIGHTS])
    {
        float position[pmtlMaxLights][4], colour[pmtlMaxLights][3], atten[pmtlMaxLights][3], range[pmtlMaxLights];
        int count = 0;
        for(int i = 0; i < pmtlMaxLights; i++)
        {
            if(!lights[i].enabled)
                continue;
            memcpy(position[count], lights[i].position, sizeof(position[0]));
            memcpy(colour[count], lights[i].colour, sizeof(colour[0]));
            memcpy(atten[count], lights[i].atten, sizeof(atten[0]));
            range[count] = lights[i].range;
            count++;
        }
        SetInt(p, U_LIGHTCOUNT, count);
        if(count)
        {
            SetFloats(p, U_LIGHTPOSITION, &position[0][0], count, 4);
            SetFloats(p, U_LIGHTCOLOUR, &colour[0][0], count, 3);
            SetFloats(p, U_LIGHTATTEN, &atten[0][0], count, 3);
            SetFloats(p, U_LIGHTRANGE, range, count, 1);
        }
        SetFloats(p, U_GLOBALAMBIENT, ambient, 1, 4);
        p.uploaded[GROUP_LIGHTS] = version[GROUP_LIGHTS];
    }

    if(p.uploaded[GROUP_FOG] != version[GROUP_FOG])
    {
        SetInt(p, U_FOG, fogEnabled);
        SetFloats(p, U_FOGCOLOUR, fogColour, 1, 3);
        SetFloats(p, U_FOGEND, &fogEnd, 1, 1);
        float scale = fogEnd != fogStart ? 1.0f / (fogEnd - fogStart) : 1.0f;
        SetFloats(p, U_FOGSCALE, &scale, 1, 1);
        p.uploaded[GROUP_FOG] = version[GROUP_FOG];
    }

    if(p.uploaded[GROUP_MATERIAL] != version[GROUP_MATERIAL])
    {
        SetInt(p, U_TEXTURED, material.textured);
        SetInt(p, U_LIT, material.lit);
        SetFloats(p, U_MATAMBIENT, material.ambient, 1, 4);
        SetFloats(p, U_MATDIFFUSE, material.diffuse, 1, 4);
        SetFloats(p, U_MATSPECULAR, material.specular, 1, 4);
        SetFloats(p, U_MATEMISSIVE, material.emissive, 1, 4);
        SetFloats(p, U_SHININESS, &material.shininess, 1, 1);
        SetInt(p, U_ALPHACOMPARE, material.alphaCompare < 0 ? 1 : material.alphaCompare);
        SetFloats(p, U_ALPHAREF, &material.alphaRef, 1, 1);
        SetInt(p, U_ALPHATOCOVERAGE, AlphaToCoverage());
        float mip = material.blended ? 0.0f : mipAlpha;
        SetFloats(p, U_MIPALPHA, &mip, 1, 1);
        SetInt(p, U_REFLECTIONTEXTURED, material.reflectionTextured);
        SetFloats(p, U_ENVBLEND, material.envBlend, 1, 4);
        SetFloats(p, U_REFRACTCOLOUR, material.refractColour, 1, 4);
        SetFloats(p, U_REFRACTINDEX, &material.refractIndex, 1, 1);
        SetFloats(p, U_REFRACTBLEND, &material.refractBlend, 1, 1);
        p.uploaded[GROUP_MATERIAL] = version[GROUP_MATERIAL];
    }

    if(p.sun && p.sunVersion != pmtlSunVersion())
    {
        float direction[3], levels[3], soft[2], range[3];
        pmtlSunParameters(direction, levels, soft, range);
        SetFloats(p, U_EYETOWORLD, pmtlSunEyeToWorld(), 1, 16);
        SetFloats(p, U_SUNDIRECTION, direction, 1, 3);
        SetFloats(p, U_SUNSOFT, soft, 1, 2);
        SetFloats(p, U_SUNRANGE, range, 1, 3);
        float sunColour[3], shadeColour[3];
        pmtlSunColours(sunColour, shadeColour);
        SetFloats(p, U_SUNCOLOUR, sunColour, 1, 3);
        SetFloats(p, U_SHADECOLOUR, shadeColour, 1, 3);
        float windows[16], info[4];
        pmtlSunMap(windows, info);
        SetFloats(p, U_SUNMAP, windows, 4, 4);
        SetFloats(p, U_SUNMAPINFO, info, 1, 4);
        float sky[4];
        pmtlSunSky(sky);
        SetFloats(p, U_SUNSKY, sky, 1, 4);
        p.sunVersion = pmtlSunVersion();
    }

    if(p.timeFrame != frameCount)
    {
        SetFloats(p, U_TIME, &frameTime, 1, 1);
        float resolution[2] = { frameWidth, frameHeight };
        SetFloats(p, U_RESOLUTION, resolution, 1, 2);
        p.timeFrame = frameCount;
    }
}

//-----------------------------------------------------------------------------
// Pipeline objects and samplers
//-----------------------------------------------------------------------------

static const MTLCompareFunction s_compare[8] =
{
    MTLCompareFunctionNever, MTLCompareFunctionAlways, MTLCompareFunctionLess, MTLCompareFunctionLessEqual,
    MTLCompareFunctionGreater, MTLCompareFunctionGreaterEqual, MTLCompareFunctionEqual, MTLCompareFunctionNotEqual
};

static const MTLStencilOperation s_stencil[6] =
{
    MTLStencilOperationKeep, MTLStencilOperationZero, MTLStencilOperationReplace, MTLStencilOperationIncrementClamp,
    MTLStencilOperationDecrementClamp, MTLStencilOperationInvert
};

// Direct3D 8's (dx8/state.cpp alphaBlendTable), as glmat.cpp
static const struct { MTLBlendOperation op; MTLBlendFactor src, dest; } s_blend[8] =
{
    { MTLBlendOperationAdd,             MTLBlendFactorOne,              MTLBlendFactorZero },                   // NONE
    { MTLBlendOperationAdd,             MTLBlendFactorSourceAlpha,      MTLBlendFactorOneMinusSourceAlpha },    // ALPHA
    { MTLBlendOperationAdd,             MTLBlendFactorOne,              MTLBlendFactorOne },                    // ADD
    { MTLBlendOperationReverseSubtract, MTLBlendFactorOne,              MTLBlendFactorOne },                    // SUBTRACT
    { MTLBlendOperationAdd,             MTLBlendFactorDestinationColor, MTLBlendFactorZero },                   // MODULATE
    { MTLBlendOperationAdd,             MTLBlendFactorDestinationColor, MTLBlendFactorSourceColor },            // MODULATE2
    { MTLBlendOperationAdd,             MTLBlendFactorDestinationColor, MTLBlendFactorSourceAlpha },            // ADDMODULATEALPHA
    { MTLBlendOperationReverseSubtract, MTLBlendFactorSourceAlpha,      MTLBlendFactorSourceAlpha }             // SUBMODULATEALPHA
};

static int TopologyClass(int primType)
{
    return primType == PMTL_LINES || primType == PMTL_LINESTRIP ? 1 : primType == PMTL_POINTS ? 2 : 0;
}

static const MTLPrimitiveType s_topology[5] =
{
    MTLPrimitiveTypeTriangle, MTLPrimitiveTypeTriangleStrip, MTLPrimitiveTypeLine, MTLPrimitiveTypeLineStrip,
    MTLPrimitiveTypePoint
};

// what a pipeline state is made for, all of it in the key (so one can be made from the key alone: WarmUp):
// program 0-5, blend 6-9, colour writes 10-13, alpha-to-coverage 16, log2 samples 17-19, topology class 20-21,
// attributes fed with current values (normal, colour, uv) 22-24. The fill mode, part of Vulkan's key, is encoder
// state here.
// Solid 25: the alpha test cannot turn a fragment down, so the function without discards is used. A function that
// may discard is shaded for every fragment that passes the depth test as it is drawn, hidden later or not; one that
// cannot is shaded once a pixel, after hidden surface removal (Apple GPUs). With the sun's rays in the function the
// overdraw was three quarters of the frame.
// Split 26: the pass has the sun's two extra targets (mtlcore.hpp SunSplit): the same blend into the second, the
// third written (27) only by the receivers the split pass shades.
enum { KEY_BLEND = 6, KEY_COLOUR_WRITE = 10, KEY_A2C = 16, KEY_SAMPLES = 17, KEY_TOPOLOGY = 20, KEY_MISSING = 22,
       KEY_SOLID = 25, KEY_SPLIT = 26, KEY_GEO = 27 };

// where the current values are in their 24 bytes, and each attribute's size
static const int s_currentOffset[PMTL_ATTRIB_COUNT] = { 0, 0, 12, 16 };
static const int s_attributeSize[PMTL_ATTRIB_COUNT] = { 12, 12, 4, 8 };

MTLRenderPipelineDescriptor* pmtlPipeline::DescribePipeline(unsigned key)
{
    Program& p = programs[key & 63];
    int blend = (key >> KEY_BLEND) & 7;
    unsigned colourWrite = (key >> KEY_COLOUR_WRITE) & 15;
    int topologyClass = (key >> KEY_TOPOLOGY) & 3;
    unsigned missing = ((key >> KEY_MISSING) & 7) << 1;

    MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
    // Metal refuses a function that writes the point size in a pipeline that draws anything else
    d.vertexFunction = topologyClass == 2 ? p.vertexPoints : p.vertex;
    d.fragmentFunction = ((key >> KEY_SOLID) & 1) && p.fragmentSolid ? p.fragmentSolid : p.fragment;

    static const MTLVertexFormat formats[PMTL_ATTRIB_COUNT] = { MTLVertexFormatFloat3, MTLVertexFormatFloat3,
                                                                MTLVertexFormatUChar4Normalized, MTLVertexFormatFloat2 };
    MTLVertexDescriptor* vertex = [MTLVertexDescriptor vertexDescriptor];
    for(int i = 0; i < PMTL_ATTRIB_COUNT; i++)
    {
        vertex.attributes[i].format = formats[i];
        vertex.attributes[i].offset = 0;
        vertex.attributes[i].bufferIndex = PMTL_BUFFER_VERTEX + i;
        MTLVertexBufferLayoutDescriptor* layout = vertex.layouts[PMTL_BUFFER_VERTEX + i];
        if(missing & (1u << i))
        {
            // one value for every vertex (Vulkan: stride 0)
            layout.stepFunction = MTLVertexStepFunctionConstant;
            layout.stepRate = 0;
            layout.stride = s_attributeSize[i];
        }
        else
        {
            layout.stepFunction = MTLVertexStepFunctionPerVertex;
            layout.stepRate = 1;
            layout.stride = MTLBufferLayoutStrideDynamic;
        }
    }
    d.vertexDescriptor = vertex;
    d.inputPrimitiveTopology = topologyClass == 1 ? MTLPrimitiveTopologyClassLine :
                               topologyClass == 2 ? MTLPrimitiveTopologyClassPoint : MTLPrimitiveTopologyClassTriangle;

    MTLRenderPipelineColorAttachmentDescriptor* attachment = d.colorAttachments[0];
    attachment.pixelFormat = (MTLPixelFormat)PMTL_FORMAT_RGBA8;
    attachment.blendingEnabled = blend != PDDI_BLEND_NONE;
    attachment.sourceRGBBlendFactor = attachment.sourceAlphaBlendFactor = s_blend[blend].src;
    attachment.destinationRGBBlendFactor = attachment.destinationAlphaBlendFactor = s_blend[blend].dest;
    attachment.rgbBlendOperation = attachment.alphaBlendOperation = s_blend[blend].op;
    // RenderState's bits are red 1, green 2, blue 4, alpha 8
    attachment.writeMask = ((colourWrite & 1) ? MTLColorWriteMaskRed : 0) | ((colourWrite & 2) ? MTLColorWriteMaskGreen : 0) |
                           ((colourWrite & 4) ? MTLColorWriteMaskBlue : 0) | ((colourWrite & 8) ? MTLColorWriteMaskAlpha : 0);
    if((key >> KEY_SPLIT) & 1)
    {
        // (a SPIR-V material's function has neither output: nothing written)
        bool outputs = p.fragmentSolid != nil || p.sun;
        MTLRenderPipelineColorAttachmentDescriptor* sun = d.colorAttachments[1];
        sun.pixelFormat = (MTLPixelFormat)PMTL_FORMAT_RGBA8;
        sun.blendingEnabled = attachment.blendingEnabled;
        sun.sourceRGBBlendFactor = sun.sourceAlphaBlendFactor = attachment.sourceRGBBlendFactor;
        sun.destinationRGBBlendFactor = sun.destinationAlphaBlendFactor = attachment.destinationRGBBlendFactor;
        sun.rgbBlendOperation = sun.alphaBlendOperation = attachment.rgbBlendOperation;
        sun.writeMask = outputs ? attachment.writeMask : MTLColorWriteMaskNone;
        MTLRenderPipelineColorAttachmentDescriptor* geo = d.colorAttachments[2];
        geo.pixelFormat = (MTLPixelFormat)PMTL_FORMAT_RGBA32F;
        geo.writeMask = outputs && ((key >> KEY_GEO) & 1) ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
    }
    d.depthAttachmentPixelFormat = (MTLPixelFormat)g_pmtl->depthFormat;
    d.stencilAttachmentPixelFormat = (MTLPixelFormat)g_pmtl->depthFormat;
    d.rasterSampleCount = 1u << ((key >> KEY_SAMPLES) & 7);
    d.alphaToCoverageEnabled = ((key >> KEY_A2C) & 1) != 0;
    return d;
}

id<MTLRenderPipelineState> pmtlPipeline::GetPipeline(int programIndex, int topologyClass, unsigned missingAttributes)
{
    int samples = g_pmtl->ActiveSamples();
    int samplesLog2 = 0;
    while((1 << samplesLog2) < samples)
        samplesLog2++;
    int blend = state.blend >= 0 && state.blend < 8 ? state.blend : 0;
    bool solid = programs[programIndex].fragmentSolid && !AlphaToCoverage() &&
                 (material.alphaCompare < 0 || material.alphaCompare == PDDI_COMPARE_ALWAYS);
    unsigned key = (unsigned)programIndex | ((solid ? 1u : 0u) << KEY_SOLID) |
                   ((g_pmtl->SplitActive() ? 1u : 0u) << KEY_SPLIT) | ((splitDraw ? 1u : 0u) << KEY_GEO) | (blend << KEY_BLEND) | ((state.colourWrite & 15) << KEY_COLOUR_WRITE) |
                   ((AlphaToCoverage() ? 1 : 0) << KEY_A2C) | (samplesLog2 << KEY_SAMPLES) |
                   (topologyClass << KEY_TOPOLOGY) | (((missingAttributes >> 1) & 7) << KEY_MISSING) | (1u << 31);

    unsigned h = (key * 2654435761u) % pipelineCapacity;
    while(pipelines[h].pipeline)
    {
        if(pipelines[h].key == key)
            return pipelines[h].pipeline;
        h = (h + 1) % pipelineCapacity;
    }
    if(pipelineCount * 2 >= pipelineCapacity)
    {
        static bool s_reported = false;
        if(!s_reported)
            fprintf(stderr, "PDDI: Metal pipeline table full\n");
        s_reported = true;
        return nil;
    }

    Uint64 started = SDL_GetPerformanceCounter();
    NSError* error = nil;
    id<MTLRenderPipelineState> pipeline = [g_pmtl->Device() newRenderPipelineStateWithDescriptor:DescribePipeline(key)
                                                                                           error:&error];
    double took = (SDL_GetPerformanceCounter() - started) * 1000.0 / SDL_GetPerformanceFrequency();
    stats.pipelineMs += took;
    if(took > stats.pipelineMaxMs)
        stats.pipelineMaxMs = took;
    if(!pipeline)
    {
        static int s_reported = 0;
        if(s_reported++ < 4)
            fprintf(stderr, "PDDI: pipeline for program %d not made (%s)\n", programIndex,
                    error ? [[error localizedDescription] UTF8String] : "no reason given");
        return nil;
    }
    pipelines[h].key = key;
    pipelines[h].pipeline = pmtlKeep(pipeline);
    pipelineCount++;
    stats.pipelines++;
    Remember(key);
    return pipeline;
}

// Warm-up. Metal keeps compiled pipeline states in a cache of its own on disk, but a state is still made when its
// first draw comes, in the middle of play. So the keys the built-in programs were drawn with are kept in a list in
// the run folder (the counterpart of vkpipelines.cache, holding only what to make), and at start-up each is
// compiled in the background and let go: when its draw comes the state is made from the cache. The keys of
// custom programs are not kept (their slots change with the shader pack). SHAR_MTL_PIPELINE_CACHE=0: no list.
static const char s_listFile[] = "mtlpipelines.list";
static const int kListMost = 2048;

static bool ListAllowed()
{
    static int s_allowed = -1;
    if(s_allowed < 0)
    {
        const char* e = getenv("SHAR_MTL_PIPELINE_CACHE");
        s_allowed = !(e && e[0] == '0');
    }
    return s_allowed != 0;
}

void pmtlPipeline::WarmUp()
{
    if(!ListAllowed())
        return;
    FILE* f = fopen(s_listFile, "r");
    if(!f)
        return;
    unsigned key;
    int started = 0;
    while(knownCount < kListMost && fscanf(f, "%x", &key) == 1)
    {
        // a list from another build or machine: only what can be made here
        bool fits = (key >> 31) == 1 && (int)(key & 63) < PGL_PROGRAM_COUNT && ((key >> KEY_BLEND) & 15) < 8 &&
                    ((key >> 14) & 3) == 0 && (1 << ((key >> KEY_SAMPLES) & 7)) <= g_pmtl->maxSamples &&
                    ((key >> KEY_TOPOLOGY) & 3) < 3 && (key >> 25 & 63) == 0;
        bool known = false;
        for(int i = 0; i < knownCount && !known; i++)
            known = knownKeys[i] == key;
        if(!fits || known)
            continue;
        if(knownCount == knownCapacity)
        {
            int capacity = knownCapacity ? knownCapacity * 2 : 256;
            unsigned* keys = (unsigned*)realloc(knownKeys, capacity * sizeof(unsigned));
            if(!keys)
                break;
            knownKeys = keys;
            knownCapacity = capacity;
        }
        knownKeys[knownCount++] = key;
        // nothing is kept: the point is that Metal has compiled it
        [g_pmtl->Device() newRenderPipelineStateWithDescriptor:DescribePipeline(key)
                                             completionHandler:^(id<MTLRenderPipelineState> made, NSError* error) {}];
        started++;
    }
    fclose(f);
    if(started && getenv("SHAR_GL_STATS"))
        fprintf(stderr, "[mtl] %d pipeline states of earlier runs compiling in the background\n", started);
}

// a state made for a draw: on the list for the next start
void pmtlPipeline::Remember(unsigned key)
{
    if(!ListAllowed() || (int)(key & 63) >= PGL_PROGRAM_COUNT || knownCount >= kListMost)
        return;
    for(int i = 0; i < knownCount; i++)
        if(knownKeys[i] == key)
            return;
    if(knownCount == knownCapacity)
    {
        int capacity = knownCapacity ? knownCapacity * 2 : 256;
        unsigned* keys = (unsigned*)realloc(knownKeys, capacity * sizeof(unsigned));
        if(!keys)
            return;
        knownKeys = keys;
        knownCapacity = capacity;
    }
    knownKeys[knownCount++] = key;
    FILE* f = fopen(s_listFile, "a");       // a few a minute at most, and whole lines survive a crash
    if(!f)
        return;
    fprintf(f, "%08x\n", key);
    fclose(f);
}

// Vulkan sets these as dynamic state; here they are an object, made once per combination that is drawn
id<MTLDepthStencilState> pmtlPipeline::GetDepthStencil()
{
    // as GL: with the depth test off nothing is compared or written; with the stencil test off its state is moot
    const RenderState& s = state;
    unsigned long long key = 1;
    if(s.depthTest)
        key |= (s.depthWrite ? 2 : 0) | ((unsigned long long)(s.depthCompare & 7) << 2);
    else
        key |= (unsigned long long)PDDI_COMPARE_ALWAYS << 2;
    if(s.stencilTest)
    {
        key |= 1u << 5 | (unsigned long long)(s.stencilCompare & 7) << 6 | (unsigned long long)(s.stencilFail % 6) << 9 |
               (unsigned long long)(s.stencilZFail % 6) << 12 | (unsigned long long)(s.stencilZPass % 6) << 15 |
               (unsigned long long)(s.stencilMask & 0xff) << 18 | (unsigned long long)(s.stencilWriteMask & 0xff) << 26;
    }
    if(depthStencilLast < depthStencilCount && depthStencils[depthStencilLast].key == key)
        return depthStencils[depthStencilLast].state;
    for(int i = 0; i < depthStencilCount; i++)
    {
        if(depthStencils[i].key == key)
        {
            depthStencilLast = i;
            return depthStencils[i].state;
        }
    }
    if(depthStencilCount == 64)
    {
        // more combinations than expected (masks that keep changing): start again
        for(int i = 0; i < depthStencilCount; i++)
            g_pmtl->RetireObject(depthStencils[i].state);
        depthStencilCount = 0;
        boundDepthStencil = nil;
    }

    MTLDepthStencilDescriptor* d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = s_compare[(key >> 2) & 7];
    d.depthWriteEnabled = (key & 2) != 0;
    if(s.stencilTest)
    {
        MTLStencilDescriptor* face = [MTLStencilDescriptor new];
        face.stencilCompareFunction = s_compare[s.stencilCompare & 7];
        face.stencilFailureOperation = s_stencil[s.stencilFail % 6];
        face.depthFailureOperation = s_stencil[s.stencilZFail % 6];
        face.depthStencilPassOperation = s_stencil[s.stencilZPass % 6];
        face.readMask = s.stencilMask & 0xff;
        face.writeMask = s.stencilWriteMask & 0xff;
        d.frontFaceStencil = face;
        d.backFaceStencil = face;
    }
    id<MTLDepthStencilState> made = [g_pmtl->Device() newDepthStencilStateWithDescriptor:d];
    if(!made)
        return nil;
    depthStencilLast = depthStencilCount;
    depthStencils[depthStencilCount].key = key;
    depthStencils[depthStencilCount].state = pmtlKeep(made);
    depthStencilCount++;
    return made;
}

id<MTLSamplerState> pmtlPipeline::GetSampler(int filter, int uv, bool mipmapped)
{
    // the setting decides when the cache is remade (not this sampler's: mipmapped and plain ones alternate, which
    // remade every sampler on each switch, thousands a frame); only mipmapped samplers use it
    float setting = g_pmtl->anisotropy ? g_pglAnisotropy : 1.0f;
    if(setting > 16.0f)     // Metal's most
        setting = 16.0f;
    if(setting < 1.0f)
        setting = 1.0f;
    float anisotropy = mipmapped ? setting : 1.0f;
    if(setting != samplerAnisotropy && samplerCount)
    {
        // the setting changed (options menu): new samplers; the old ones go once the frames using them are done
        for(int i = 0; i < samplerCount; i++)
            g_pmtl->RetireObject(samplers[i].sampler);
        samplerCount = 0;
        whiteSampler = nil;
        memset(boundSamplers, 0, sizeof(boundSamplers));
    }
    samplerAnisotropy = setting;

    unsigned key = (filter & 7) | ((uv & 3) << 3) | ((mipmapped ? 1 : 0) << 5);
    for(int i = 0; i < samplerCount; i++)
        if(samplers[i].key == key)
            return samplers[i].sampler;
    if(samplerCount == 64)
        return samplers[0].sampler;

    // as glmat.cpp's tables: point for PDDI_FILTER_NONE and _MIPMAP (2), linear otherwise; GL's clamp is edge clamp
    bool linear = filter != PDDI_FILTER_NONE && filter != 2;
    MTLSamplerDescriptor* d = [MTLSamplerDescriptor new];
    d.magFilter = linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    d.minFilter = linear || mipmapped ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    d.mipFilter = mipmapped ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNotMipmapped;
    d.sAddressMode = d.tAddressMode = d.rAddressMode =
        uv == PDDI_UV_TILE ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
    d.maxAnisotropy = (NSUInteger)anisotropy;
    id<MTLSamplerState> sampler = [g_pmtl->Device() newSamplerStateWithDescriptor:d];
    if(!sampler)
        return nil;
    samplers[samplerCount].key = key;
    samplers[samplerCount].sampler = pmtlKeep(sampler);
    samplerCount++;
    return sampler;
}

//-----------------------------------------------------------------------------
// Drawing
//-----------------------------------------------------------------------------

// sets what the draw needs on the core's encoder: the pipeline and depth/stencil states, the encoder state that
// changed (all of it on a new encoder), the uniform block, textures and samplers. false when nothing can be drawn.
bool pmtlPipeline::Bind(int primType, unsigned missingAttributes)
{
    if(!ready || primType < 0 || primType > PMTL_POINTS)
        return false;

    // textures first, as the Vulkan pipeline (their uploads run before the frame's draws either way)
    id<MTLTexture> views[SAMPLER_COUNT];
    id<MTLSamplerState> samplersUsed[SAMPLER_COUNT];
    int index = material.program >= 0 && material.program < PGL_PROGRAM_COUNT ? material.program : PGL_PROGRAM_SIMPLE;
    if(material.custom >= 0 && material.custom < customCount)
        index = PGL_PROGRAM_COUNT + material.custom;
    Program& p = programs[index];
    pmtlTexture* textures[2] = { material.textured ? texture : NULL, material.reflectionTextured ? reflection : NULL };
    for(int s = 0; s < 2; s++)
    {
        views[s] = white.texture;
        samplersUsed[s] = nil;
        if(p.binding[s] < 0 || !textures[s])
            continue;
        id<MTLTexture> view = textures[s]->Prepare();
        if(view)
        {
            views[s] = view;
            samplersUsed[s] = GetSampler(filterMode, uvMode, g_pglMipmaps && textures[s]->HasMipmaps() &&
                                         filterMode != PDDI_FILTER_NONE);
        }
    }
    views[SAMPLER_SCREEN] = screen.texture ? screen.texture : white.texture;
    samplersUsed[SAMPLER_SCREEN] = nil;
    if(!whiteSampler)
        whiteSampler = GetSampler(PDDI_FILTER_NONE, PDDI_UV_CLAMP, false);
    for(int s = 0; s < SAMPLER_COUNT; s++)
    {
        if(!samplersUsed[s])
            samplersUsed[s] = s == SAMPLER_SCREEN ? GetSampler(PDDI_FILTER_BILINEAR, PDDI_UV_CLAMP, false) : whiteSampler;
    }

    id<MTLRenderCommandEncoder> encoder = g_pmtl->Encoder();
    if(!encoder)
        return false;
    bool fresh = boundGeneration != g_pmtl->EncoderGeneration();
    if(fresh)
    {
        // a new encoder (or the core's clear drew with its own state): nothing of ours is set
        boundGeneration = g_pmtl->EncoderGeneration();
        boundPipeline = nil;
        boundDepthStencil = nil;
        boundBlock = nil;
        boundScene = boundWorld = nil;
        memset(boundTextures, 0, sizeof(boundTextures));
        memset(boundSamplers, 0, sizeof(boundSamplers));
        memset(boundSunBuffers, 0, sizeof(boundSunBuffers));
        scissorEmpty = false;
        // winding is judged on screen as Vulkan and GL judge it (mtlcore.hpp); no depth bias, as the Vulkan pipeline
        [encoder setFrontFacingWinding:MTLWindingCounterClockwise];
        [encoder setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
    }

    missingAttributes &= (1u << PMTL_ATTRIB_NORMAL) | (1u << PMTL_ATTRIB_COLOUR) | (1u << PMTL_ATTRIB_UV);
    // split: a receiver seen by the world's camera is shaded by the split pass (others by the map alone, as Low)
    splitDraw = g_pmtl->SplitActive() && programs[index].sun && SunReceiver() && pmtlSunWorldCamera();
    id<MTLRenderPipelineState> pipeline = GetPipeline(index, TopologyClass(primType), missingAttributes);
    if(!pipeline)
        return false;
    if(pipeline != boundPipeline)
    {
        [encoder setRenderPipelineState:pipeline];
        boundPipeline = pipeline;
    }
    id<MTLDepthStencilState> depthStencil = GetDepthStencil();
    if(!depthStencil)
        return false;
    if(depthStencil != boundDepthStencil)
    {
        [encoder setDepthStencilState:depthStencil];
        boundDepthStencil = depthStencil;
    }

    // encoder state
    const RenderState& s = state;
    if(fresh || memcmp(s.viewport, applied.viewport, sizeof(s.viewport)) != 0 || s.depthMin != applied.depthMin ||
       s.depthMax != applied.depthMax)
    {
        // clip y points up and rows start at the top: the viewport as it is (Vulkan: flipped by a negative height)
        MTLViewport v = { (double)s.viewport[0], (double)s.viewport[1], (double)s.viewport[2], (double)s.viewport[3],
                          s.depthMin, s.depthMax };
        if(s.viewport[2] <= 0 || s.viewport[3] <= 0)
        {
            v.originX = v.originY = 0.0;
            v.width = v.height = 1.0;
        }
        [encoder setViewport:v];
        memcpy(applied.viewport, s.viewport, sizeof(s.viewport));
        applied.depthMin = s.depthMin;
        applied.depthMax = s.depthMax;
    }
    if(fresh || s.scissor != applied.scissor || memcmp(s.scissorRect, applied.scissorRect, sizeof(s.scissorRect)) != 0)
    {
        // inside the target: Metal takes no other
        int w = g_pmtl->Target().colour.width, h = g_pmtl->Target().colour.height;
        int x0 = 0, y0 = 0, x1 = w, y1 = h;
        if(s.scissor)
        {
            x0 = s.scissorRect[0];
            y0 = s.scissorRect[1];
            x1 = x0 + s.scissorRect[2];
            y1 = y0 + s.scissorRect[3];
            x0 = x0 < 0 ? 0 : x0 > w ? w : x0;
            y0 = y0 < 0 ? 0 : y0 > h ? h : y0;
            x1 = x1 < x0 ? x0 : x1 > w ? w : x1;
            y1 = y1 < y0 ? y0 : y1 > h ? h : y1;
        }
        // nor an empty one: those draws are left out instead
        scissorEmpty = x1 == x0 || y1 == y0;
        if(!scissorEmpty)
        {
            MTLScissorRect r = { (NSUInteger)x0, (NSUInteger)y0, (NSUInteger)(x1 - x0), (NSUInteger)(y1 - y0) };
            [encoder setScissorRect:r];
        }
        applied.scissor = s.scissor;
        memcpy(applied.scissorRect, s.scissorRect, sizeof(s.scissorRect));
    }
    if(scissorEmpty)
        return false;
    if(fresh || s.cull != applied.cull || s.cullFront != applied.cullFront)
    {
        [encoder setCullMode:!s.cull ? MTLCullModeNone : s.cullFront ? MTLCullModeFront : MTLCullModeBack];
        applied.cull = s.cull;
        applied.cullFront = s.cullFront;
    }
    if(fresh || s.fill != applied.fill)
    {
        // outlines for PDDI_FILL_WIRE; Metal has no point fill: drawn solid, as the Vulkan renderer on MoltenVK
        [encoder setTriangleFillMode:(s.fill & 3) == PDDI_FILL_WIRE ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
        applied.fill = s.fill;
    }
    if(fresh || s.stencilRef != applied.stencilRef)
    {
        [encoder setStencilReferenceValue:s.stencilRef & 0xff];
        applied.stencilRef = s.stencilRef;
    }
    primitive = (int)s_topology[primType];

    // the uniform block, copied to the ring when it changed (or the frame is new: the old copy's ring was reset)
    UploadUniforms(p);
    id<MTLAccelerationStructure> sunScene = p.sun ? pmtlSunScene() : nil;      // none without ray queries
    id<MTLAccelerationStructure> sunWorld = p.sun ? pmtlSunWorldScene() : nil;
    pmtlBufferRef sunBuffers[4] = { nil, nil, nil, nil };
    bool sunMade = p.sun && pmtlSunBuffers(sunBuffers);
    if(p.sun && p.offset[U_SUN] >= 0)
    {
        float direction[3], levels[3], soft[2], range[3];
        pmtlSunParameters(direction, levels, soft, range);
        float sun[4] = { 0.0f, levels[0], levels[1], levels[2] };
        if(sunMade && (sunScene || !pmtlSunRays()) && SunReceiver())
        {
            sun[0] = material.lit ? 2.0f : 1.0f;
            if(splitDraw)
            {
                sun[0] += 4.0f;
                g_pmtl->NoteSplitDraw();
            }
        }
        if(memcmp(p.block + p.offset[U_SUN], sun, sizeof(sun)) != 0)
            SetFloats(p, U_SUN, sun, 1, 4);
    }
    if(p.blockChanged || p.blockSerial != g_pmtl->FrameSerial())
    {
        // whole 16 bytes: the functions' struct for the block ends on its alignment
        size_t size = p.blockSize > 0 ? ((size_t)p.blockSize + 15) & ~(size_t)15 : 16;
        size_t align = g_pmtl->uniformAlignment < 16 ? 16 : g_pmtl->uniformAlignment;
        pmtlBufferRef blockBuffer = nil;
        unsigned char* dst = (unsigned char*)g_pmtl->Transient(size, align, &blockBuffer, &p.blockOffset);
        if(!dst)
            return false;
        p.blockBuffer = blockBuffer;
        memcpy(dst, p.block, p.blockSize);
        memset(dst + p.blockSize, 0, size - p.blockSize);
        p.blockChanged = false;
        p.blockSerial = g_pmtl->FrameSerial();
        stats.uniformCopies++;
    }
    if(p.blockBuffer != boundBlock)
    {
        [encoder setVertexBuffer:p.blockBuffer offset:p.blockOffset atIndex:PMTL_BUFFER_BLOCK];
        [encoder setFragmentBuffer:p.blockBuffer offset:p.blockOffset atIndex:PMTL_BUFFER_BLOCK];
        boundBlock = p.blockBuffer;
        boundBlockOffset = p.blockOffset;
    }
    else if(p.blockOffset != boundBlockOffset)
    {
        [encoder setVertexBufferOffset:p.blockOffset atIndex:PMTL_BUFFER_BLOCK];
        [encoder setFragmentBufferOffset:p.blockOffset atIndex:PMTL_BUFFER_BLOCK];
        boundBlockOffset = p.blockOffset;
    }

    // textures and samplers, fragment stage only: the vertex stage declares none (pglVertexDeclarations)
    for(int i = 0; i < SAMPLER_COUNT; i++)
    {
        int slot = p.binding[i];
        if(slot < 0 || slot >= BOUND_SLOTS)
            continue;
        if(views[i] != boundTextures[slot])
        {
            [encoder setFragmentTexture:views[i] atIndex:slot];
            boundTextures[slot] = views[i];
        }
        if(samplersUsed[i] != boundSamplers[slot])
        {
            [encoder setFragmentSamplerState:samplersUsed[i] atIndex:slot];
            boundSamplers[slot] = samplersUsed[i];
        }
    }

    // the sun's scenes and storage buffers, at their bindings. They exist whenever a program has the sun's code
    // (pmtlSunReady is false once they could not be made, and that is known before the first program is built).
    if(sunScene && sunScene != boundScene)
    {
        if(!boundScene)
            pmtlSunUse(encoder);    // once a pass: the structures the scenes refer to
        [encoder setFragmentAccelerationStructure:sunScene atBufferIndex:kSunBinding];
        boundScene = sunScene;
    }
    if(sunWorld && sunWorld != boundWorld)
    {
        [encoder setFragmentAccelerationStructure:sunWorld atBufferIndex:kSunBinding + 5];
        boundWorld = sunWorld;
    }
    for(int i = 0; i < 4 && sunMade; i++)
    {
        if(sunBuffers[i] && sunBuffers[i] != boundSunBuffers[i])
        {
            [encoder setFragmentBuffer:sunBuffers[i] offset:0 atIndex:kSunBinding + 1 + i];
            boundSunBuffers[i] = sunBuffers[i];
        }
    }

    // attributes the draw's buffers lack: the current values, in the ring, read once for the whole draw
    preparedMissing = missingAttributes;
    if(missingAttributes)
    {
        unsigned char values[sizeof(currentValues)];
        memcpy(values, current.normal, 12);
        memcpy(values + 12, current.colour, 4);
        memcpy(values + 16, current.uv, 8);
        if(currentSerial != g_pmtl->FrameSerial() || memcmp(values, currentValues, sizeof(values)) != 0)
        {
            pmtlBufferRef buffer = nil;
            size_t offset = 0;
            unsigned char* dst = (unsigned char*)g_pmtl->Transient(sizeof(values), 16, &buffer, &offset);
            if(!dst)
                return false;
            memcpy(dst, values, sizeof(values));
            memcpy(currentValues, values, sizeof(values));
            currentBuffer = buffer;
            currentOffset = offset;
            currentSerial = g_pmtl->FrameSerial();
        }
    }
    stats.draws++;
    return true;
}

// the sun (mtlsun.hpp): what it shades (3D, depth-writing, opaque or alpha-blended as characters fading near the camera
// are: not the HUD, sky, glows or particles) and what casts
bool pmtlPipeline::SunReceiver() const
{
    return pmtlSunOn() && projection[15] == 0.0f && state.depthTest && state.depthWrite &&
           (state.blend == PDDI_BLEND_NONE || state.blend == PDDI_BLEND_ALPHA) &&
           material.program != PGL_PROGRAM_REFRACTION && pmtlSunInView(projection);
}

bool pmtlPipeline::SunCaster() const
{
    return SunReceiver() && (material.alphaCompare < 0 || material.alphaCompare == PDDI_COMPARE_ALWAYS ||
                             SunAlphaTexture());
}

// alpha-tested (greater, greater or equal) with a texture: the ray reads its alpha
pmtlTexture* pmtlPipeline::SunAlphaTexture() const
{
    bool tested = material.alphaCompare == PDDI_COMPARE_GREATER || material.alphaCompare == PDDI_COMPARE_GREATEREQUAL;
    return tested && material.textured ? texture : NULL;
}

bool pmtlPipeline::Prepare(int primType, unsigned missing)
{
    return Bind(primType, missing);
}

// one buffer per attribute, its stride given here (the layouts' are dynamic); missing ones read the current values
void pmtlPipeline::BindVertexBuffers(id<MTLRenderCommandEncoder> encoder, const pmtlBufferRef* buffers,
                                     const size_t* offsets, const size_t* strides)
{
    for(int a = 0; a < PMTL_ATTRIB_COUNT; a++)
    {
        if(preparedMissing & (1u << a))
            [encoder setVertexBuffer:currentBuffer offset:currentOffset + s_currentOffset[a] atIndex:PMTL_BUFFER_VERTEX + a];
        else
            [encoder setVertexBuffer:buffers[a] offset:offsets[a] attributeStride:strides[a] atIndex:PMTL_BUFFER_VERTEX + a];
    }
}

void pmtlPipeline::Draw(const pmtlBufferRef* buffers, const size_t* offsets, const size_t* strides, unsigned vertexCount)
{
    id<MTLRenderCommandEncoder> encoder = g_pmtl->Encoder();
    if(!encoder || vertexCount == 0)
        return;
    BindVertexBuffers(encoder, buffers, offsets, strides);
    [encoder drawPrimitives:(MTLPrimitiveType)primitive vertexStart:0 vertexCount:vertexCount];
}

// 16-bit indices. Metal ends a strip at index 0xFFFF whatever is asked; no prim buffer has that many vertices.
void pmtlPipeline::DrawIndexed(const pmtlBufferRef* buffers, const size_t* offsets, const size_t* strides,
                               id<MTLBuffer> indexBuffer, size_t indexOffset, unsigned indexCount)
{
    id<MTLRenderCommandEncoder> encoder = g_pmtl->Encoder();
    if(!encoder || !indexBuffer || indexCount == 0)
        return;
    BindVertexBuffers(encoder, buffers, offsets, strides);
    [encoder drawIndexedPrimitives:(MTLPrimitiveType)primitive
                        indexCount:indexCount
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:indexBuffer
                 indexBufferOffset:indexOffset];
}

void pmtlPipeline::BeginStream(int primType)
{
    streamPrim = primType;
    streamCount = 0;
}

void pmtlPipeline::Emit(float x, float y, float z)
{
    if(streamCount == streamCapacity)
    {
        int capacity = streamCapacity ? streamCapacity * 2 : 1024;
        pmtlVertex* v = (pmtlVertex*)realloc(streamVerts, capacity * sizeof(pmtlVertex));
        if(!v)
            return;
        streamVerts = v;
        streamCapacity = capacity;
    }
    pmtlVertex& v = streamVerts[streamCount++];
    v = current;
    v.position[0] = x;
    v.position[1] = y;
    v.position[2] = z;
}

void pmtlPipeline::EndStream()
{
    if(!ready || streamCount == 0)
        return;
    if(!Bind(streamPrim, 0))
        return;
    pmtlBufferRef buffer = nil;
    size_t offset = 0;
    unsigned size = streamCount * sizeof(pmtlVertex);
    void* dst = g_pmtl->Transient(size, 16, &buffer, &offset);
    if(!dst)
        return;
    memcpy(dst, streamVerts, size);
    pmtlBufferRef buffers[PMTL_ATTRIB_COUNT] = { buffer, buffer, buffer, buffer };
    size_t offsets[PMTL_ATTRIB_COUNT] = { offset + offsetof(pmtlVertex, position), offset + offsetof(pmtlVertex, normal),
                                          offset + offsetof(pmtlVertex, colour), offset + offsetof(pmtlVertex, uv) };
    size_t strides[PMTL_ATTRIB_COUNT] = { sizeof(pmtlVertex), sizeof(pmtlVertex), sizeof(pmtlVertex), sizeof(pmtlVertex) };
    Draw(buffers, offsets, strides, streamCount);
    stats.streamDraws++;
}

//-----------------------------------------------------------------------------
// Refraction's screen copy
//-----------------------------------------------------------------------------

static bool s_recaptureScreen = false;

void pmtlRecaptureScreen()
{
    s_recaptureScreen = true;
}

void pmtlPipeline::CaptureScreen()
{
    if(screenFrame == frameCount && screen.texture && !s_recaptureScreen)
        return;
    screenFrame = frameCount;
    s_recaptureScreen = false;
    int w = g_pmtl->Width(), h = g_pmtl->Height();
    if(!screen.texture || screen.width != w || screen.height != h)
    {
        g_pmtl->Retire(screen);
        // a render target too: a multisampled frame is resolved into it
        if(!g_pmtl->CreateImage(w, h, 1, PMTL_FORMAT_RGBA8, 1, PMTL_USAGE_SAMPLED | PMTL_USAGE_TARGET, &screen))
            return;
    }
    g_pmtl->BeginRendering();       // the frame must exist
    g_pmtl->EndRendering();
    id<MTLCommandBuffer> cmd = g_pmtl->Cmd();
    pmtlImage& colour = g_pmtl->Target().colour;
    if(!cmd || !colour.texture || colour.width != w || colour.height != h)
        return;
    if(colour.samples > 1)
    {
        // Metal resolves at the end of a render pass only: an empty one that keeps the multisampled contents
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = colour.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
        pass.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
        pass.colorAttachments[0].resolveTexture = screen.texture;
        [[cmd renderCommandEncoderWithDescriptor:pass] endEncoding];
    }
    else
    {
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromTexture:colour.texture
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1)
                    toTexture:screen.texture
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
    }
    // the next draw finds a new encoder (pmtlCore::EncoderGeneration) and binds the copy
}

//-----------------------------------------------------------------------------
// Statistics (SHAR_GL_STATS=1, as the GL pipeline's)
//-----------------------------------------------------------------------------

static int s_statsEnabled = -1;
static Uint64 s_frameStart;

void pmtlPipeline::FrameStats()
{
    static Uint32 last = 0;
    if(s_statsEnabled < 0)
    {
        const char* e = getenv("SHAR_GL_STATS");
        s_statsEnabled = e && e[0] == '1';
        last = SDL_GetTicks();
    }
    if(!s_statsEnabled)
        return;
    s_frameStart = SDL_GetPerformanceCounter();
    stats.frames++;
    if(SDL_GetTicks() - last < 5000)
        return;
    last = SDL_GetTicks();
    float f = (float)stats.frames;
    fprintf(stderr, "[mtl] per frame: %.0f draws (%.0f streamed), %.0f uniform copies; %u new pipelines (%d cached, %.1f ms, "
            "longest %.1f); render time %.3f ms CPU\n", stats.draws / f, stats.streamDraws / f, stats.uniformCopies / f,
            stats.pipelines, pipelineCount, stats.pipelineMs, stats.pipelineMaxMs, stats.cpuMs / f);
    memset(&stats, 0, sizeof(stats));
}

void pmtlPipeline::FrameEnd()
{
    if(s_statsEnabled <= 0)
        return;
    stats.cpuMs += (SDL_GetPerformanceCounter() - s_frameStart) * 1000.0 / SDL_GetPerformanceFrequency();
}

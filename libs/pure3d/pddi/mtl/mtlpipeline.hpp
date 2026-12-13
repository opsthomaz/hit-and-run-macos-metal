// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer pipeline (as pvkPipeline, vk/vkpipeline.hpp, and pglPipeline, glpipeline.hpp)
//=============================================================================

// The same CPU-side fixed-function state as the GL pipeline (matrices, lights, fog, material, current vertex values)
// drawn with the same programs (glshaders.cpp, PVK defined: Metal's clip space is Vulkan's but for y, mtlcore.hpp).
// The programs' loose uniforms become one uniform block (GL_EXT_vulkan_glsl_relaxed); each program keeps a CPU copy
// of its block, written as GL took glUniform* calls, and copied to the frame's transient ring when it changed.
//
// Binding (shar_glslang.h; no descriptor sets in Metal): the block is buffer PMTL_BUFFER_BLOCK of the vertex and the
// fragment stage; a sampler2D at SPIR-V binding N is texture N and sampler N of the stage that uses it (Program's
// binding[]); the sun's storage buffers and scenes are buffers at their bindings; vertex attribute a comes from
// buffer PMTL_BUFFER_VERTEX + a of the vertex stage (one attribute per buffer, offset 0 in the layout: streams
// interleave, prim buffers do not, attributes a prim buffer lacks take the current values).
//
// The rest of the GL state the pddi set is RenderState. Blending, colour writes, alpha-to-coverage, the target's
// samples and the topology class choose the render pipeline state (cached by key); depth and stencil tests an
// MTLDepthStencilState (cached by key); viewport, scissor, culling, fill mode and the stencil reference are set on
// the encoder as they change. All of it is set again when pmtlCore::EncoderGeneration changes: nothing set on an
// encoder outlives it. Metal has no point fill (drawn solid) and always restarts strips at index 0xFFFF.
//
// Vertex strides are given with each draw (MTLBufferLayoutStrideDynamic, macOS 14), as the Vulkan pipeline's dynamic
// binding strides. An attribute a prim buffer lacks is read once for the whole draw (constant step function) from the
// current values in the ring: which attributes those are is part of the pipeline state's key.

#ifndef _MTLPIPELINE_HPP_
#define _MTLPIPELINE_HPP_

#include <pddi/mtl/mtlcore.hpp>
#include <pddi/gl/glshaders.hpp>

class pmtlTexture;

// one vertex of an immediate-mode stream (as pglVertex)
struct pmtlVertex
{
    float position[3];
    float normal[3];
    float uv[2];
    unsigned char colour[4];
};

const int pmtlMaxLights = 8;
const int pmtlMaxCustomPrograms = 32;
enum { PMTL_CULL_GAME, PMTL_CULL_NONE };      // as PGL_CULL_*

// the vertex attributes: attribute(a) in the functions, buffer PMTL_BUFFER_VERTEX + a (one attribute per buffer:
// streams interleave, prim buffers do not). Formats: float3, float3, uchar4 normalised (r, g, b, a), float2.
enum { PMTL_ATTRIB_POSITION, PMTL_ATTRIB_NORMAL, PMTL_ATTRIB_COLOUR, PMTL_ATTRIB_UV, PMTL_ATTRIB_COUNT };

enum pmtlTopology { PMTL_TRIANGLES, PMTL_TRISTRIP, PMTL_LINES, PMTL_LINESTRIP, PMTL_POINTS };   // pddiPrimType order

class pmtlPipeline
{
public:
    // as pglPipeline::Material
    struct Material
    {
        int program;
        int custom;
        bool textured;
        bool reflectionTextured;
        bool lit;
        int alphaCompare;
        float alphaRef;
        bool blended;
        float ambient[4];
        float diffuse[4];
        float specular[4];
        float emissive[4];
        float shininess;
        float envBlend[4];
        float refractColour[4];
        float refractIndex;
        float refractBlend;
    };

    // the GL state of the GL pddi, as the context and materials set it
    struct RenderState
    {
        bool cull;
        bool cullFront;             // else back (PDDI_CULL_INVERTED)
        bool depthTest, depthWrite;
        int depthCompare;           // pddiCompareMode
        bool stencilTest;
        int stencilCompare;
        unsigned stencilRef, stencilMask, stencilWriteMask;
        int stencilFail, stencilZFail, stencilZPass;    // pddiStencilOp
        unsigned colourWrite;       // RGBA bits
        int blend;                  // pddiBlendMode, PDDI_BLEND_NONE = off
        int fill;                   // pddiFillMode
        int viewport[4];            // x, y (from the top), width, height in pixels
        float depthMin, depthMax;
        bool scissor;
        int scissorRect[4];         // x, y (from the top), width, height
    } state;

    pmtlPipeline();
    ~pmtlPipeline();

    bool Init();
    void Shutdown();

    void SetProjection(const float* m);
    const float* GetProjection() const { return projection; }
    void SetModelView(const float* m);
    void LoadIdentity();
    void SetLight(int i, bool enabled, const float* position, const float* colour, float attenA, float attenB, float attenC,
                  float range);
    void SetAmbient(const float* colour);
    void EnableFog(bool enable);
    void SetFog(const float* colour, float start, float end);
    void SetMaterial(const Material& m);

    // the material's textures and how they are sampled (pddiFilterMode, pddiUVMode); NULL: none
    void SetTextures(pmtlTexture* base, pmtlTexture* reflection, int filterMode, int uvMode);

    pmtlVertex current;
    void BeginStream(int primType);
    void Emit(float x, float y, float z);
    void EndStream();

    // prim buffers: the material's state bound on the core's encoder for a draw of primType (pddiPrimType order,
    // pmtlTopology) from buffers that lack the attributes in missingAttributes (bits 1 << PMTL_ATTRIB_*: they take
    // the current values); false: nothing to draw with. Then one Draw or DrawIndexed, with nothing else encoded in
    // between.
    bool Prepare(int primType, unsigned missingAttributes);
#ifdef __OBJC__
    // the draw Prepare set up: per attribute its buffer, the offset of the first vertex's value and the stride
    // (entries of missing attributes are ignored); DrawIndexed: 16-bit indices at indexOffset
    void Draw(const pmtlBufferRef* buffers, const size_t* offsets, const size_t* strides, unsigned vertexCount);
    void DrawIndexed(const pmtlBufferRef* buffers, const size_t* offsets, const size_t* strides,
                     id<MTLBuffer> indexBuffer, size_t indexOffset, unsigned indexCount);
#endif

    int BuildCustomProgram(const char* name, const char* source);
    // a user's SPIR-V fragment module, as the Vulkan renderer takes it (fitted to the vertex stage, then to MSL)
    int BuildCustomSpirv(const char* name, const unsigned* words, size_t count, const char* pragmas);
    int CustomCull(int slot) const;
    void ReleaseCustomPrograms();
    int CustomProgramCount() const { return customCount; }

    void NewFrame(int width, int height);
    void SetTextureFiltering(bool mipmaps, float anisotropy);
    void CaptureScreen();       // refraction: the frame so far, sampled as uScreen
    void Invalidate() { boundGeneration = 0; }  // after other code set its own state on the core's encoder

    // the sun (vksun.hpp): this draw is shaded by it / casts its shadows
    bool SunReceiver() const;
    void SunMask(void* encoder);        // the split pass (called by pmtlCore::ResolveTarget)
    bool SunCaster() const;
    pmtlTexture* SunAlphaTexture() const;
    const Material& GetMaterial() const { return material; }
    const float* GetModelView() const { return modelView; }

    void FrameStats();
    void FrameEnd();
    struct Stats { unsigned frames, draws, streamDraws, pipelines, uniformCopies, uploads; double cpuMs, pipelineMs, pipelineMaxMs; } stats;

private:
    enum { GROUP_MATRICES, GROUP_LIGHTS, GROUP_FOG, GROUP_MATERIAL, GROUP_COUNT };
    enum { SAMPLER_TEXTURE, SAMPLER_REFLECTION, SAMPLER_SCREEN, SAMPLER_COUNT };

    struct Program
    {
        bool built;
        pmtlFunctionRef vertex, vertexPoints, fragment;    // vertexPoints: with the point size, for PMTL_POINTS
        pmtlFunctionRef fragmentSolid;      // fragment without the alpha test's discards (nil: none), KEY_SOLID
        int blockSize;
        int offset[U_COUNT];        // in the block, -1: not in this program
        int stride[U_COUNT];        // array element stride
        int glType[U_COUNT];
        int binding[SAMPLER_COUNT]; // texture and sampler index, -1: not used
        unsigned char* block;       // CPU copy of the uniform block
        bool blockChanged;
        pmtlBufferRef blockBuffer;  // its copy in this frame's ring
        size_t blockOffset;
        unsigned long long blockSerial;
        unsigned uploaded[GROUP_COUNT];
        unsigned timeFrame;
        int cull;
        bool sun;                   // built with the sun's code (PVK_SUN)
        unsigned sunVersion;
        // a custom GLSL program: what it was built from, to build it again with or without the sun's rays
        char* customName;
        char* customSource;
    };

    void Changed(int group) { version[group]++; }
    bool AlphaToCoverage() const;
    bool BuildProgram(Program& p, const char* name, const char* header, const char* fragmentBody, bool custom,
                      const char* fragmentHeader, const char* vertexBody, const unsigned* spirvFragment = NULL,
                      size_t spirvWords = 0);
    void ReleaseProgram(Program& p);
    bool BuildCustom(Program& p, const char* name, const char* source);
    void RebuildSunPrograms();
    bool FitSpirv(unsigned* words, size_t count, const unsigned* vertexWords, size_t vertexCount, const Program& p,
                  const char* name);
    void UploadUniforms(Program& p);
    void SetFloats(Program& p, int u, const float* v, int count, int components);
    void SetInt(Program& p, int u, int v);
    bool Bind(int primType, unsigned missingAttributes);
    void WarmUp();
    void Remember(unsigned key);
    bool SunInline() const;     // the materials trace the sun's rays themselves (not split, mtlcore.hpp SunSplit)
#ifdef __OBJC__
    id<MTLRenderPipelineState> GetPipeline(int programIndex, int topologyClass, unsigned missingAttributes);
    MTLRenderPipelineDescriptor* DescribePipeline(unsigned key);
    id<MTLDepthStencilState> GetDepthStencil();
    id<MTLSamplerState> GetSampler(int filterMode, int uvMode, bool mipmapped);
    void BindVertexBuffers(id<MTLRenderCommandEncoder> encoder, const pmtlBufferRef* buffers, const size_t* offsets,
                           const size_t* strides);
#endif

    bool ready;
    bool sunRays;               // the programs hold the sun's ray tracing code (SunInline when they were built)
    // the split pass: its program (fragment stage only), a screen triangle and the pipeline state; splitDraw: the draw
    // being bound is a receiver the pass will shade (it writes fragGeo)
    Program mask;
    pmtlFunctionRef maskVertex;
    pmtlRenderPipelineRef maskPipeline;
    bool splitDraw;
    float mipAlpha;
    Program programs[PGL_PROGRAM_COUNT + pmtlMaxCustomPrograms];
    int customCount;
    unsigned frameCount;
    float frameTime, frameWidth, frameHeight;
    unsigned version[GROUP_COUNT];

    // render pipeline states by key (program, blend, colour mask, alpha-to-coverage, samples, topology class, the
    // attributes fed with current values)
    struct CachedPipeline { unsigned key; pmtlRenderPipelineRef pipeline; };
    CachedPipeline* pipelines;
    int pipelineCapacity, pipelineCount;

    // the built-in programs' keys of earlier runs and this one (mtlpipelines.list): compiled in the background at
    // start-up, so their first draw finds them in Metal's cache
    unsigned* knownKeys;
    int knownCount, knownCapacity;

    // depth/stencil states by key (tests, writes, compare functions, stencil operations and masks)
    struct CachedDepthStencil { unsigned long long key; pmtlDepthStencilRef state; };
    CachedDepthStencil depthStencils[64];
    int depthStencilCount, depthStencilLast;

    // samplers by filter, address mode, mipmapping
    struct CachedSampler { unsigned key; pmtlSamplerRef sampler; };
    CachedSampler samplers[64];
    int samplerCount;
    float samplerAnisotropy;    // the setting the cached samplers were made with

    pmtlImage white;            // for samplers a draw does not set
    pmtlSamplerRef whiteSampler;

    // what the core's encoder has (reset when pmtlCore::EncoderGeneration changes: 0 is never current). Argument
    // tables belong to the encoder, not to the pipeline state: textures and buffers stay bound across programs.
    enum { BOUND_SLOTS = 8 };       // texture and sampler indices a program may use
    unsigned boundGeneration;
    pmtlRenderPipelineRef boundPipeline;
    pmtlDepthStencilRef boundDepthStencil;
    RenderState applied;
    bool scissorEmpty;              // the applied scissor leaves nothing to draw
    int primitive;                  // MTLPrimitiveType of the draw Prepare set up
    unsigned preparedMissing;
    pmtlBufferRef boundBlock;
    size_t boundBlockOffset;
    pmtlTextureRef boundTextures[BOUND_SLOTS];
    pmtlSamplerRef boundSamplers[BOUND_SLOTS];
    pmtlAccelRef boundScene, boundWorld;
    pmtlBufferRef boundSunBuffers[4];

    // the current values of missing attributes (normal, colour, uv), in the ring: copied again when they change
    pmtlBufferRef currentBuffer;
    size_t currentOffset;
    unsigned long long currentSerial;
    unsigned char currentValues[24];

    pmtlTexture* texture;
    pmtlTexture* reflection;
    int filterMode, uvMode;

    // the refraction programs' screen copy
    pmtlImage screen;
    unsigned screenFrame;

    pmtlVertex* streamVerts;
    int streamCount, streamCapacity;
    int streamPrim;

    float projection[16];
    float modelView[16];
    struct Light
    {
        bool enabled;
        float position[4];
        float colour[3];
        float atten[3];
        float range;
    } lights[pmtlMaxLights];
    float ambient[4];
    bool fogEnabled;
    float fogColour[3];
    float fogStart, fogEnd;
    Material material;
};

void pmtlRecaptureScreen();

// user material shaders (gl/glcustom.cpp, shared): from BeginFrame
void pmtlCustomUpdate(pmtlPipeline* pipeline);

#endif

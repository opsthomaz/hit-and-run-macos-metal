/* Linux port: GLSL -> SPIR-V for the Vulkan renderer (libs/pure3d/pddi/vk), built on glslang as its own shared
   library (libshar_glslang.so). glslang allocates with C++ new throughout; inside the game binary that would come
   from the game's fixed-size heaps (code/memory/srrmemory.cpp), so it lives in a library that cannot see the game's
   operator new and is called through this C interface.

   Shaders are the GL renderer's GLSL (#version 330, loose uniforms), compiled with GL_EXT_vulkan_glsl_relaxed
   rules: the uniforms that are not samplers go into one uniform block (set 0, binding 0), samplers get bindings
   from 1 up in the order they are declared, and the vertex outputs are matched to the fragment inputs by name.
   The reflection tells the caller where each uniform sits in the block (std140), so it can fill the block as GL
   took glUniform* calls. */

#ifndef SHAR_GLSLANG_H
#define SHAR_GLSLANG_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct
{
    char name[64];      /* arrays without "[0]" */
    int offset;         /* bytes into the uniform block; -1 for samplers */
    int glType;         /* GL_FLOAT_VEC4, GL_SAMPLER_2D, ... */
    int arraySize;      /* 1 unless an array */
    int arrayStride;    /* std140: 16 for every array element */
    int binding;        /* samplers: the descriptor binding (set 0) */
    int stages;         /* 1 vertex, 2 fragment */
} shar_glsl_uniform;

typedef struct
{
    unsigned* vertex;           /* SPIR-V words */
    size_t vertexWords;
    unsigned* fragment;
    size_t fragmentWords;
    int blockSize;              /* bytes of the uniform block (0: none) */
    int blockBinding;           /* 0 */
    int uniformCount;
    shar_glsl_uniform* uniforms;
    char* log;                  /* errors and warnings; NULL when there were none */
} shar_glsl_program;

/* Compiles and links. header (may be NULL) goes before both sources, fragmentHeader (may be NULL) before the
   fragment source instead of header. Returns 1 on success; on failure 0, with the reason in result->log. Thread
   safe. Free the result with shar_glsl_free either way. */
int shar_glsl_compile(const char* name, const char* header, const char* vertexSource, const char* fragmentHeader,
                      const char* fragmentSource, shar_glsl_program* result);
void shar_glsl_free(shar_glsl_program* result);

/* Standard Vulkan GLSL (no relaxed rules, no binding shifts) -> SPIR-V, for user shaders compiled ahead of time
   (port/spirv.py) and the renderer's compute passes. stage 0 vertex, 1 fragment, 2 compute. Returns 1 on success; *words / *log (either may be NULL) are freed
   with shar_spirv_free. */
int shar_spirv_compile(const char* name, int stage, const char* source, unsigned** words, size_t* count, char** log);
void shar_spirv_free(void* p);

#ifdef __APPLE__
/* macOS, the Metal renderer (libs/pure3d/pddi/mtl): SPIR-V -> Metal Shading Language through SPIRV-Cross
   (port/third_party/spirv-cross, in this library for the same reason as glslang). The input is any module the
   functions above made (or a user's *.spv, or one the renderer patched): shar_glsl_program's vertex and fragment
   words, shar_spirv_compile's for compute.

   Where things land in Metal's argument tables is fixed, so the renderer needs no table of its own:
     uniform block, storage buffer, acceleration structure at binding N -> buffer index N (shar_glsl_program's block: 0)
     push constants                                                   -> buffer index SHAR_MSL_PUSH_BUFFER
     sampler2D (and other combined samplers) at binding N             -> texture index N and sampler index N
     separate texture / sampler at binding N                          -> texture index N / sampler index N
     vertex input at location N                                       -> attribute(N)
   The descriptor set is ignored (the renderers use set 0 only). Buffer indices from SHAR_MSL_VERTEX_BUFFER up are
   left to the renderer for its vertex buffers. Clip space is Vulkan's (z 0..1), so the same GLSL (PVK defined)
   serves both; clip y points up in Metal: what Vulkan draws with a negative viewport height needs nothing here,
   what it draws with a positive one sets flipVertexY. */

enum { SHAR_MSL_PUSH_BUFFER = 14, SHAR_MSL_VERTEX_BUFFER = 16 };

/* shar_msl_resource.kind */
enum { SHAR_MSL_UNIFORM_BLOCK, SHAR_MSL_STORAGE_BUFFER, SHAR_MSL_PUSH_CONSTANTS, SHAR_MSL_ACCELERATION_STRUCTURE,
       SHAR_MSL_SAMPLED_TEXTURE, SHAR_MSL_TEXTURE, SHAR_MSL_SAMPLER, SHAR_MSL_STORAGE_TEXTURE };

typedef struct shar_msl_options
{
    int mslVersion;         /* major * 100 + minor (204, 300, ...); 0: SHAR_MSL_DEFAULT_VERSION */
    int flipVertexY;        /* vertex: clip y negated (the picture upside down in the target) */
    int pointSize;          /* vertex: keep gl_PointSize. Only for functions that draw points: Metal refuses a
                               function that writes the point size in a pipeline that draws triangles or lines */
    int invariantPosition;  /* vertex: [[position, invariant]]: the same position from every program that computes
                               it the same way (multi-pass draws, decals); the library must be compiled with
                               preserveInvariance */
} shar_msl_options;

#define SHAR_MSL_DEFAULT_VERSION 300

typedef struct
{
    char name[64];          /* the GLSL name (a block's: the block name) */
    int kind;               /* SHAR_MSL_* */
    int set, binding;       /* as in the SPIR-V (-1 for push constants) */
    int buffer;             /* Metal indices, -1 where the kind has none */
    int texture;
    int sampler;
} shar_msl_resource;

typedef struct shar_msl_shader
{
    char* source;           /* Metal Shading Language */
    char entry[32];         /* the function's name in it ("main0": main is taken in MSL) */
    int resourceCount;
    shar_msl_resource* resources;
    unsigned inputMask;     /* vertex: the attribute locations the function reads */
    int rayQuery;           /* uses ray queries (intersection_query: MSL 2.4, a device with supportsRaytracing) */
    char* log;              /* the reason on failure; NULL otherwise */
} shar_msl_shader;

/* stage 0 vertex, 1 fragment, 2 compute (as shar_spirv_compile). options may be NULL (all zero). Returns 1 on
   success; on failure 0 with the reason in result->log. Thread safe. Free the result with shar_msl_free either way. */
int shar_msl_compile(const unsigned* words, size_t count, int stage, const shar_msl_options* options,
                     shar_msl_shader* result);
void shar_msl_free(shar_msl_shader* result);
#endif

#ifdef __cplusplus
}
#endif

#endif

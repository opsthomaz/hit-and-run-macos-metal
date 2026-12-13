// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer context and prim buffers (as pvkContext, vk/vkcon.hpp, and pglContext, glcon.hpp)
//=============================================================================

#ifndef _MTLCON_HPP_
#define _MTLCON_HPP_

#include <pddi/pddi.hpp>
#include <pddi/base/basecontext.hpp>
#include <pddi/mtl/mtlpipeline.hpp>

class pmtlDisplay;
class pmtlDevice;
class pmtlExtGamma;

class pmtlContext : public pddiBaseContext
{
public:
    pmtlContext(pmtlDevice* dev, pmtlDisplay* disp);
    ~pmtlContext();

    void BeginFrame();
    void EndFrame();
    void Clear(unsigned bufferMask);
    void SetScissor(pddiRect* rect);

    pddiPrimStream* BeginPrims(pddiShader* material, pddiPrimType primType, unsigned vertexType, int vertexCount = 0, unsigned pass = 0);
    void EndPrims(pddiPrimStream* stream);
    void DrawPrimBuffer(pddiShader* material, pddiPrimBuffer* buffer);

    int GetMaxLights();
    void SetAmbientLight(pddiColour col);

    void SetCullMode(pddiCullMode mode);
    void SetMaterialCull(int cull);     // PMTL_CULL_*, as pglContext::SetMaterialCull

    void EnableZBuffer(bool enable);
    void SetZCompare(pddiCompareMode compareMode);
    void SetZWrite(bool);
    void SetColourWrite(bool red, bool green, bool blue, bool alpha);
    void SetZBias(float bias);
    void SetZRange(float n, float f);

    void EnableStencilBuffer(bool enable);
    void SetStencilCompare(pddiCompareMode compare);
    void SetStencilRef(int ref);
    void SetStencilMask(unsigned mask);
    void SetStencilWriteMask(unsigned mask);
    void SetStencilOp(pddiStencilOp failOp, pddiStencilOp zFailOp, pddiStencilOp zPassOp);

    void SetFillMode(pddiFillMode mode);

    void EnableFog(bool enable);
    void SetFog(pddiColour colour, float start, float end);

    int GetMaxTextureDimension(void);

    pddiExtension* GetExtension(unsigned extID);
    bool VerifyExtension(unsigned extID);

    pmtlDisplay* GetDisplay(void) { return display; }
    pmtlPipeline* GetPipeline(void) { return pipeline; }

protected:
    void LoadHardwareMatrix(pddiMatrixType id);
    void SetupHardwareProjection(void);
    void SetupHardwareLight(int);
    void BeginTiming(void);
    float EndTiming(void);
    void ApplyCull(void);

    pmtlDevice* device;
    pmtlDisplay* display;
    pmtlPipeline* pipeline;
    int materialCull;
    pmtlExtGamma* extGamma;
    pddiShader* defaultShader;
};

class pmtlPrimBufferStream;

// as pglPrimBuffer: the arrays in CPU memory (filled on loader threads), copied to a device buffer by Display when
// they changed: positions, then the normals, UVs and colours the format has, then the indices
class pmtlPrimBuffer : public pddiPrimBuffer
{
public:
    pmtlPrimBuffer(pmtlContext* context, pddiPrimType type, unsigned vertexFormat, int nVertex, int nIndex);
    ~pmtlPrimBuffer();

    pddiPrimBufferStream* Lock();
    void Unlock(pddiPrimBufferStream* stream);
    unsigned char* LockIndexBuffer();
    void UnlockIndexBuffer(int count);
    void SetIndices(unsigned short* indices, int count);

    bool CheckMemImageVersion(int version) { return false; }
    void* LockMemImage(unsigned) { return NULL; }
    void UnlockMemImage() { }
    unsigned GetMemImageLength() { return 0; }
    void SetMemImageParam(unsigned param, unsigned value) { }

    void SetUsedSize(int size) { useSize = size > 0 ? (unsigned)size : 0; }

    void Display(void);

protected:
    bool Upload(void);

    friend class pmtlPrimBufferStream;
    pmtlPrimBufferStream* stream;
    pmtlContext* context;
    pddiPrimType primType;
    unsigned vertexType;

    float* coord;
    float* normal;
    float* uv;
    unsigned char* colour;
    unsigned allocated;
    unsigned total;
    unsigned short* indices;
    unsigned indexCount;
    unsigned indexUsed;
    unsigned useSize;
    float* coordBase;
    float* normalBase;
    float* uvBase;
    unsigned char* colourBase;

    pmtlBuffer buffer;          // the arrays' own device buffer (none while they are streamed)
    // what Display draws from: buffer, or the frame's transient ring for arrays rewritten every frame
    pmtlBufferRef drawBuffer;
    size_t drawBase;
    bool streamed;
    unsigned long long uploadSerial;    // the frame of the last copy
    size_t normalOffset, uvOffset, colourOffset, indexOffset;
    // the sun (vksun.hpp): smooth normals made for a buffer without them (after the indices), its scene id
    size_t sunNormalOffset;
    bool sunNormals;
    unsigned sunId, sunVersion;
    volatile bool changed;
    float mem;
};

#endif

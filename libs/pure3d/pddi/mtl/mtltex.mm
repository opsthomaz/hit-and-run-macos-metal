// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer textures (see mtltex.hpp; the pddi side follows gltex.cpp, the rest vk/vktex.cpp)
//=============================================================================

#include <pddi/mtl/mtltex.hpp>
#include <pddi/mtl/mtlcon.hpp>
#include <pddi/mtl/mtlsun.hpp>

#include <pddi/base/debug.hpp>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// the DXT kinds, named as gltex.cpp's (GL_EXT_texture_compression_s3tc values)
#define PGL_COMPRESSED_RGBA_S3TC_DXT1 0x83F1
#define PGL_COMPRESSED_RGBA_S3TC_DXT3 0x83F2
#define PGL_COMPRESSED_RGBA_S3TC_DXT5 0x83F3

static int Log2(int x)
{
    int r = 0;
    while((1 << r) < x)
        r++;
    return (1 << r) == x ? r : -1;
}

pmtlTexture::pmtlTexture(pmtlContext* c)
{
    context = c;
    xSize = ySize = 0;
    type = PDDI_TEXTYPE_RGB;
    nMipMap = 0;
    priority = 15;
    memset(&lock, 0, sizeof(lock));
    bits = NULL;
    compressedFormat = 0;
    blockBytes = 0;
    memset(&image, 0, sizeof(image));
    dirty = true;
}

pmtlTexture::~pmtlTexture()
{
    if(bits)
    {
        for(int i = 0; i < nMipMap + 1; i++)
            delete [] bits[i];
        delete [] bits;
    }
    if(g_pmtl)
        g_pmtl->Retire(image);
    pmtlSunForgetTexture(this);

    if(compressedFormat)
    {
        int total = 0;
        for(int i = 0; i < nMipMap + 1; i++)
            total += MipBytes(i);
        context->ADD_STAT(PDDI_STAT_TEXTURE_ALLOC_DXTN, -(float)total / 1024);
        context->ADD_STAT(PDDI_STAT_TEXTURE_COUNT_DXTN, -1);
        return;
    }
    context->ADD_STAT(PDDI_STAT_TEXTURE_ALLOC_32BIT, -(float)((xSize * ySize * 4) / 1024));
    context->ADD_STAT(PDDI_STAT_TEXTURE_COUNT_32BIT, -1);
}

int pmtlTexture::MipBytes(int mip)
{
    int w = xSize >> mip, h = ySize >> mip;
    if(w < 1) w = 1;
    if(h < 1) h = 1;
    return ((w + 3) / 4) * ((h + 3) / 4) * blockBytes;
}

bool pmtlTexture::Create(int x, int y, int bpp, int alphaDepth, int nMip, pddiTextureType ty, pddiTextureUsageHint usageHint)
{
    xSize = x;
    ySize = y;
    nMipMap = nMip;
    type = PDDI_TEXTYPE_RGB;

    // the D3D8 pddi's power-of-two rule for art; dynamic textures (mods' video textures) may be any size
    bool dxt = ty == PDDI_TEXTYPE_DXT1 || ty == PDDI_TEXTYPE_DXT2 || ty == PDDI_TEXTYPE_DXT3 ||
               ty == PDDI_TEXTYPE_DXT4 || ty == PDDI_TEXTYPE_DXT5;
    bool anySize = usageHint == PDDI_USAGE_DYNAMIC && !dxt;
    if((Log2(xSize) < 0 || Log2(ySize) < 0) && !anySize)
    {
        fprintf(stderr, "pmtlTexture: rejected %dx%d texture (not a power of two)\n", xSize, ySize);
        lastError = PDDI_TEX_NOT_POW_2;
        return false;
    }
    int maxSize = g_pmtl ? g_pmtl->maxTextureSize : 2048;
    if(xSize > maxSize || ySize > maxSize)
    {
        lastError = PDDI_TEX_TOO_BIG;
        return false;
    }

    switch(ty)
    {
        case PDDI_TEXTYPE_DXT1: compressedFormat = PGL_COMPRESSED_RGBA_S3TC_DXT1; lock.format = PDDI_PIXEL_DXT1; break;
        case PDDI_TEXTYPE_DXT2: compressedFormat = PGL_COMPRESSED_RGBA_S3TC_DXT3; lock.format = PDDI_PIXEL_DXT2; break;
        case PDDI_TEXTYPE_DXT3: compressedFormat = PGL_COMPRESSED_RGBA_S3TC_DXT3; lock.format = PDDI_PIXEL_DXT3; break;
        case PDDI_TEXTYPE_DXT4: compressedFormat = PGL_COMPRESSED_RGBA_S3TC_DXT5; lock.format = PDDI_PIXEL_DXT4; break;
        case PDDI_TEXTYPE_DXT5: compressedFormat = PGL_COMPRESSED_RGBA_S3TC_DXT5; lock.format = PDDI_PIXEL_DXT5; break;
        default: compressedFormat = 0; break;
    }
    if(compressedFormat)
    {
        type = ty;
        blockBytes = compressedFormat == PGL_COMPRESSED_RGBA_S3TC_DXT1 ? 8 : 16;
        bits = new char*[nMipMap + 1];
        int total = 0;
        for(int i = 0; i < nMipMap + 1; i++)
        {
            bits[i] = new char[MipBytes(i)];
            memset(bits[i], 0, MipBytes(i));
            total += MipBytes(i);
        }
        lock.depth = blockBytes == 8 ? 4 : 8;
        lock.native = true;
        context->ADD_STAT(PDDI_STAT_TEXTURE_ALLOC_DXTN, (float)total / 1024);
        context->ADD_STAT(PDDI_STAT_TEXTURE_COUNT_DXTN, 1);
        return true;
    }

    bits = new char*[nMipMap + 1];
    for(int i = 0; i < nMipMap + 1; i++)
    {
        int w = xSize >> i, h = ySize >> i;
        bits[i] = new char[(w < 1 ? 1 : w) * (h < 1 ? 1 : h) * 4];
    }

    // 0xAARRGGBB words: B, G, R, A bytes, MTLPixelFormatBGRA8Unorm
    lock.depth = 32;
    lock.format = PDDI_PIXEL_ARGB8888;
    lock.native = true;
    for(int c = 0; c < 4; c++)
        lock.rgbaLShift[c] = lock.rgbaRShift[c] = 0;
    lock.rgbaMask[0] = 0x00ff0000;
    lock.rgbaMask[1] = 0x0000ff00;
    lock.rgbaMask[2] = 0x000000ff;
    lock.rgbaMask[3] = 0xff000000;

    context->ADD_STAT(PDDI_STAT_TEXTURE_ALLOC_32BIT, (float)((xSize * ySize * 4) / 1024));
    context->ADD_STAT(PDDI_STAT_TEXTURE_COUNT_32BIT, 1);
    return true;
}

pddiPixelFormat pmtlTexture::GetPixelFormat()
{
    return compressedFormat ? lock.format : PDDI_PIXEL_ARGB8888;
}

int pmtlTexture::GetWidth()       { return xSize; }
int pmtlTexture::GetHeight()      { return ySize; }
int pmtlTexture::GetDepth()       { return compressedFormat ? lock.depth : 32; }
int pmtlTexture::GetNumMipMaps()  { return nMipMap; }
int pmtlTexture::GetAlphaDepth()  { return 8; }

pddiLockInfo* pmtlTexture::Lock(int mipMap, pddiRect* rect)
{
    PDDIASSERT(mipMap <= nMipMap);
    lock.width = xSize >> mipMap;
    lock.height = ySize >> mipMap;
    if(lock.width < 1) lock.width = 1;
    if(lock.height < 1) lock.height = 1;
    if(compressedFormat)
    {
        // as D3D8's FillLockInfo for DXT: the blocks as stored
        lock.pitch = ((lock.width + 3) / 4) * blockBytes;
        lock.bits = bits[mipMap];
        return &lock;
    }
    // bottom-up, as the GL pddi
    lock.pitch = -lock.width * 4;
    lock.bits = bits[mipMap] + (lock.width * (lock.height - 1) * 4);
    return &lock;
}

void pmtlTexture::Unlock(int mipLevel)
{
    dirty = true;       // a new image from bits[] at the next Prepare (render thread)
}

void pmtlTexture::SetPriority(int p)  { priority = p; }
int pmtlTexture::GetPriority(void)    { return priority; }
void pmtlTexture::Prefetch(void)      {}
void pmtlTexture::Discard(void)       {}
int pmtlTexture::GetNumPaletteEntries(void)                  { return 0; }
void pmtlTexture::SetPalette(int nEntries, pddiColour* p)    {}
int pmtlTexture::GetPalette(pddiColour* palette)             { return 0; }

// Uploads go into the frame's upload command buffer, which runs before its draws. The old image is retired, not
// overwritten: frames in flight may still sample it (video textures change every frame).
bool pmtlTexture::AlphaMask(unsigned char* mask, int size)
{
    if(!bits || !bits[0] || xSize <= 0 || ySize <= 0)
        return false;
    const unsigned* pixels = (const unsigned*)bits[0];
    unsigned* decoded = NULL;
    if(compressedFormat)
    {
        decoded = (unsigned*)malloc((size_t)xSize * ySize * 4);
        if(!decoded)
            return false;
        pglDecodeDXT((const unsigned char*)bits[0], xSize, ySize, compressedFormat, decoded);
        pixels = decoded;
    }
    for(int y = 0; y < size; y++)
        for(int x = 0; x < size; x++)
            mask[y * size + x] = (unsigned char)(pixels[(y * ySize / size) * xSize + x * xSize / size] >> 24);
    free(decoded);
    return true;
}

// Vulkan's VK_FORMAT_BC1_RGBA / BC2 / BC3 blocks
static MTLPixelFormat BlockFormat(unsigned compressedFormat)
{
    return compressedFormat == PGL_COMPRESSED_RGBA_S3TC_DXT1 ? MTLPixelFormatBC1_RGBA :
           compressedFormat == PGL_COMPRESSED_RGBA_S3TC_DXT3 ? MTLPixelFormatBC2_RGBA : MTLPixelFormatBC3_RGBA;
}

id<MTLTexture> pmtlTexture::Prepare(void)
{
    if(!dirty && image.texture)
        return image.texture;
    if(!g_pmtl || !bits)
        return nil;
    dirty = false;
    g_pmtl->Retire(image);

    bool bc = compressedFormat && g_pmtl->bcTextures;
    unsigned format = bc ? (unsigned)BlockFormat(compressedFormat) : (unsigned)PMTL_FORMAT_BGRA8;

    // the first level only, as the GL pddi; uncompressed images get a full mip chain (texture-filtering setting).
    // The alpha-tested art's coverage per level is the programs' business (uMipAlpha), not the chain's.
    int mips = 1;
    if(!bc)
    {
        while((xSize >> mips) > 0 || (ySize >> mips) > 0)
            mips++;
    }
    if(!g_pmtl->CreateImage(xSize, ySize, mips, format, 1, PMTL_USAGE_SAMPLED, &image))
    {
        static bool s_reported = false;
        if(!s_reported)
            fprintf(stderr, "PDDI: out of video memory: textures are missing (close other programs using the GPU or "
                            "lower the resolution)\n");
        s_reported = true;
        dirty = true;       // retried on the next use
        return nil;
    }

    // rows of blocks for BC (a level smaller than a block is still one whole block), of pixels otherwise
    size_t rowBytes = bc ? (size_t)((xSize + 3) / 4) * blockBytes : (size_t)xSize * 4;
    size_t size = bc ? (size_t)MipBytes(0) : rowBytes * ySize;
    pmtlBufferRef staging = nil;
    size_t offset = 0;
    void* dst = g_pmtl->Transient(size, 16, &staging, &offset);
    if(!dst)
    {
        g_pmtl->Retire(image);
        dirty = true;
        return nil;
    }
    if(compressedFormat && !bc)
        pglDecodeDXT((const unsigned char*)bits[0], xSize, ySize, compressedFormat, (unsigned*)dst);
    else
        memcpy(dst, bits[0], size);

    // the frame's upload encoder: its command buffer is committed before the frame's draws, so this is safe while
    // the core's render pass is open
    id<MTLBlitCommandEncoder> blit = g_pmtl->UploadBlit();
    if(!blit)
    {
        g_pmtl->Retire(image);
        dirty = true;
        return nil;
    }
    [blit copyFromBuffer:staging
            sourceOffset:offset
       sourceBytesPerRow:rowBytes
     sourceBytesPerImage:size
              sourceSize:MTLSizeMake(xSize, ySize, 1)
               toTexture:image.texture
        destinationSlice:0
        destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];

    // the mip chain, each level filtered from the one above (Vulkan's linear blits)
    if(mips > 1)
        [blit generateMipmapsForTexture:image.texture];
    return image.texture;
}

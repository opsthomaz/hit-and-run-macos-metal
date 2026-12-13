// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer device (see mtldev.hpp; as vk/vkdev.cpp and gldev.cpp)
//=============================================================================

#include <pddi/mtl/mtldev.hpp>
#include <pddi/mtl/mtlcon.hpp>
#include <pddi/mtl/mtldisplay.hpp>
#include <pddi/mtl/mtlmat.hpp>
#include <pddi/mtl/mtltex.hpp>

#include <pddi/base/debug.hpp>
#include <shar_mods.h>
#include <stdio.h>
#include <string.h>

#define PDDI_MTL_BUILD 1

static pmtlDevice gblDevice;
pddiDisplayInfo pmtlDisplayInfo[1];
static pddiModeInfo displayModes[1024];

int pddiCreateMetal(int versionMajor, int versionMinor, pddiDevice** device)
{
    if((versionMajor != PDDI_VERSION_MAJOR) || (versionMinor != PDDI_VERSION_MINOR))
    {
        *device = NULL;
        return PDDI_VERSION_ERROR;
    }
    *device = &gblDevice;
    return PDDI_OK;
}

pmtlDevice::pmtlDevice()
{
    context = NULL;
}

pmtlDevice::~pmtlDevice()
{
}

void pmtlDevice::GetLibraryInfo(pddiLibInfo* info)
{
    info->versionMajor = PDDI_VERSION_MAJOR;
    info->versionMinor = PDDI_VERSION_MINOR;
    info->versionBuild = PDDI_MTL_BUILD;
    info->libID = PDDI_LIBID_OPENGL;        // the closest the pddi has; nothing tests it
}

unsigned pmtlDevice::GetCaps()
{
    return 0;
}

unsigned pglFillDisplayModes(pddiModeInfo* modes);     // as the GL pddi lists them (gldisplay.cpp)

int pmtlDevice::GetDisplayInfo(pddiDisplayInfo** info)
{
    static bool generated = false;
    *info = pmtlDisplayInfo;
    if(generated)
        return 1;
    generated = true;
    pmtlDisplayInfo[0].id = 0;
    strcpy(pmtlDisplayInfo[0].description, "Metal Device");
    pmtlDisplayInfo[0].pci = 0;
    pmtlDisplayInfo[0].vendor = 0;
    pmtlDisplayInfo[0].fullscreenOnly = false;
    pmtlDisplayInfo[0].caps = 0;
    pmtlDisplayInfo[0].nDisplayModes = pglFillDisplayModes(displayModes);
    pmtlDisplayInfo[0].modeInfo = displayModes;
    return 1;
}

const char* pmtlDevice::GetDeviceDescription()
{
    return "Metal";
}

void pmtlDevice::SetCurrentContext(pddiRenderContext* c)
{
    context = c;
}

pddiRenderContext* pmtlDevice::GetCurrentContext(void)
{
    return context;
}

pddiDisplay* pmtlDevice::NewDisplay(int id)
{
    pddiDisplayInfo* dummy;
    GetDisplayInfo(&dummy);
    PDDIASSERT(id < 1);
    pmtlDisplay* display = new pmtlDisplay;
    if(display->GetLastError() != PDDI_OK)
    {
        delete display;
        return NULL;
    }
    return display;
}

pddiRenderContext* pmtlDevice::NewRenderContext(pddiDisplay* display)
{
    pmtlContext* c = new pmtlContext(this, (pmtlDisplay*)display);
    if(c->GetLastError() != PDDI_OK)
    {
        delete c;
        return NULL;
    }
    return c;
}

pddiTexture* pmtlDevice::NewTexture(pddiTextureDesc* desc)
{
    pmtlTexture* tex = new pmtlTexture((pmtlContext*)context);
    if(!tex->Create(desc->GetSizeX(), desc->GetSizeY(), desc->GetBitDepth(), desc->GetAlphaDepth(),
                    desc->GetMipMapCount(), desc->GetType(), desc->GetUsage()))
    {
        lastError = tex->GetLastError();
        delete tex;
        return NULL;
    }
    return tex;
}

// shader names as gldev.cpp (the D3D8 pddi's table)
static pddiBaseShader* AllocSimpleShader(pddiRenderContext* c, const char*, const char*)     { return new pmtlMat((pmtlContext*)c); }
static pddiBaseShader* AllocReflectionShader(pddiRenderContext* c, const char*, const char*) { return new pmtlReflectionMat((pmtlContext*)c); }
static pddiBaseShader* AllocErrorShader(pddiRenderContext* c, const char*, const char*)      { return new pmtlErrorMat((pmtlContext*)c); }
static pddiBaseShader* AllocRefractionShader(pddiRenderContext* c, const char*, const char*) { return new pmtlRefractionMat((pmtlContext*)c); }

static void pmtlInstallShaders()
{
    static bool installed = false;
    if(installed)
        return;
    installed = true;
    pddiBaseShader::InstallShader("simple",      AllocSimpleShader, NULL);
    pddiBaseShader::InstallShader("lightweight", AllocSimpleShader, NULL);
    pddiBaseShader::InstallShader("error",       AllocErrorShader, NULL);
    pddiBaseShader::InstallShader("environment", AllocReflectionShader, NULL);
    pddiBaseShader::InstallShader("spheremap",   AllocReflectionShader, NULL);
    if(shar_ModHackRequired("RefractionShaderSupport"))
        pddiBaseShader::InstallShader("refract", AllocRefractionShader, NULL);
}

pddiShader* pmtlDevice::NewShader(const char* name, const char* aux)
{
    pmtlInstallShaders();
    pddiBaseShader* mat = pddiBaseShader::AllocateShader(context, name, aux);
    if(mat->GetLastError() != PDDI_OK)
    {
        delete mat;
        return NULL;
    }
    ((pmtlMat*)mat)->SetTypeName(name);
    return mat;
}

pddiPrimBuffer* pmtlDevice::NewPrimBuffer(pddiPrimBufferDesc* desc)
{
    return new pmtlPrimBuffer((pmtlContext*)context, desc->GetPrimType(), desc->GetVertexFormat(), desc->GetVertexCount(),
                             desc->GetIndexCount());
}

void pmtlDevice::AddCustomShader(const char* name, const char* aux)
{
}

void pmtlDevice::Release(void)
{
}

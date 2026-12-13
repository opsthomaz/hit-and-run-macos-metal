// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer device (as pglDevice, gl/gldev.hpp)
//=============================================================================

#ifndef _MTLDEV_HPP_
#define _MTLDEV_HPP_

#include <pddi/pddi.hpp>

class pmtlDevice : public pddiDevice
{
public:
    pmtlDevice();
    ~pmtlDevice();

    void        GetLibraryInfo(pddiLibInfo* info);
    const char* GetDeviceDescription();
    int         GetDisplayInfo(pddiDisplayInfo** info);
    unsigned    GetCaps();

    void SetCurrentContext(pddiRenderContext* context);
    pddiRenderContext* GetCurrentContext();

    pddiDisplay* NewDisplay(int id);
    pddiRenderContext* NewRenderContext(pddiDisplay* display);
    pddiTexture* NewTexture(pddiTextureDesc* desc);
    pddiPrimBuffer* NewPrimBuffer(pddiPrimBufferDesc* desc);
    pddiShader* NewShader(const char* name, const char* aux = NULL);

    void AddCustomShader(const char* name, const char* aux = NULL);
    void Release(void);

protected:
    pddiRenderContext* context;
};

// the Metal pddi (p3d's platform layer calls it instead of pddiCreate when the window is a Metal one)
int pddiCreateMetal(int versionMajor, int versionMinor, pddiDevice** device);

#endif

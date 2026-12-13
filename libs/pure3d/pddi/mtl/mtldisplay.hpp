// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer display (as pvkDisplay, vk/vkdisplay.hpp, and pglDisplay, gl/display_linux/gldisplay.hpp)
//=============================================================================

#ifndef _MTLDISPLAY_HPP_
#define _MTLDISPLAY_HPP_

#include <pddi/pddi.hpp>
#include <pddi/mtl/mtlpipeline.hpp>
#include <sys/time.h>
#include <SDL2/SDL.h>

class pmtlContext;

class pmtlDisplay : public pddiDisplay
{
public:
    pmtlDisplay();
    ~pmtlDisplay();

    bool InitDisplay(const pddiDisplayInit*);
    bool InitDisplay(int x, int y, int bpp);
    pddiDisplayInfo* GetDisplayInfo(void);
    int GetHeight(void);
    int GetWidth(void);
    int GetDepth(void);
    pddiDisplayMode GetDisplayMode(void);
    int GetNumColourBuffer(void);
    unsigned GetBufferMask(void);
    unsigned GetFreeTextureMem(void);
    void SwapBuffers();
    unsigned Screenshot(pddiColour* buffer, int nBytes);

    void SetWindowHandle(void* sdlWindow);
    void* GetWindowHandle();

    void BeginTiming();
    float EndTiming();

    void SetContext(pmtlContext* c) { context = c; }
    pmtlPipeline* GetPipeline(void) { return &pipeline; }

    void SetAntialiasing(int samples);
    void BeginFrameTarget(void);        // pmtlContext::BeginFrame
    void PostProcess(int stage);        // pglPostStage: resolves, then the user's post shaders (mtlpost.mm)

    void SetGamma(float r, float g, float b);
    void GetGamma(float* r, float* g, float* b);

private:
    pddiDisplayMode mode;
    int winWidth, winHeight, winBitDepth;
    pmtlContext* context;
    float gammaR, gammaG, gammaB;
    SDL_Window* window;
    pmtlPipeline pipeline;
    int msaaRequested;
    struct timeval beginTime;
};

void pmtlSetAntialiasing(int samples);
void pmtlPostProcessScene();

#endif

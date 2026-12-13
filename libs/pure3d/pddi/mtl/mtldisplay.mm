// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer display (see mtldisplay.hpp; as vk/vkdisplay.cpp, window handling as gldisplay.cpp)
//=============================================================================

#include <pddi/mtl/mtldisplay.hpp>
#include <pddi/mtl/mtlcon.hpp>
#include <pddi/mtl/mtlpost.hpp>

#include <SDL2/SDL_metal.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pmtlDisplay* s_display = NULL;

pmtlDisplay::pmtlDisplay()
{
    s_display = this;
    mode = PDDI_DISPLAY_WINDOW;
    winWidth = 640;
    winHeight = 480;
    winBitDepth = 32;
    context = NULL;
    gammaR = gammaG = gammaB = 1.0f;
    window = NULL;
    SetAntialiasing(4);     // until the settings are read (Win32Platform's default too)
    memset(&beginTime, 0, sizeof(beginTime));
}

pmtlDisplay::~pmtlDisplay()
{
    if(g_pmtl)
        g_pmtl->WaitIdle();     // the core itself is never shut down (the process ends with it)
    pipeline.Shutdown();
    if(s_display == this)
        s_display = NULL;
}

void pmtlDisplay::SetWindowHandle(void* sdlWindow)
{
    window = (SDL_Window*)sdlWindow;
}

void* pmtlDisplay::GetWindowHandle()
{
    return (void*)window;
}

void pglSetTextureFiltering(int mipmaps, int anisotropy);

// the platform layer created the window with SDL_WINDOW_METAL and started Metal on it (pmtlStart)
bool pmtlDisplay::InitDisplay(const pddiDisplayInit* init)
{
    assert(window && "pmtlDisplay: SetWindowHandle(SDL_Window*) must be called before InitDisplay");
    if(!g_pmtl)
        return false;
    mode = init->displayMode;
    winBitDepth = init->bpp;

    // as gldisplay.cpp: borderless covers the desktop, exclusive switches to the closest mode, else a window
    if(mode == PDDI_DISPLAY_FULLSCREEN_DESKTOP)
    {
        if((SDL_GetWindowFlags(window) & SDL_WINDOW_FULLSCREEN_DESKTOP) == SDL_WINDOW_FULLSCREEN)
            SDL_SetWindowFullscreen(window, 0);     // as gldisplay.cpp: leave exclusive first (Wayland)
        SDL_SetWindowFullscreen(window, SDL_WINDOW_FULLSCREEN_DESKTOP);
    }
    else if(mode == PDDI_DISPLAY_FULLSCREEN)
    {
        SDL_SetWindowFullscreen(window, 0);
        SDL_DisplayMode want, closest;
        memset(&want, 0, sizeof(want));
        want.w = init->xsize;
        want.h = init->ysize;
        int display = SDL_GetWindowDisplayIndex(window);
        if(SDL_GetClosestDisplayMode(display < 0 ? 0 : display, &want, &closest) != NULL)
            SDL_SetWindowDisplayMode(window, &closest);
        SDL_SetWindowSize(window, init->xsize, init->ysize);
        SDL_SetWindowFullscreen(window, SDL_WINDOW_FULLSCREEN);
    }
    else
    {
        SDL_SetWindowFullscreen(window, 0);
        SDL_SetWindowSize(window, init->xsize, init->ysize);
    }

    if(!pipeline.Init())
        return false;
    pglSetTextureFiltering(-1, -1);

    int w = init->xsize, h = init->ysize;
    if(mode == PDDI_DISPLAY_FULLSCREEN || mode == PDDI_DISPLAY_FULLSCREEN_DESKTOP)
        SDL_Metal_GetDrawableSize(window, &w, &h);
    return InitDisplay(w, h, init->bpp);
}

bool pmtlDisplay::InitDisplay(int x, int y, int bpp)
{
    winWidth = x;
    winHeight = y;
    if(g_pmtl)
        g_pmtl->SetSize(x, y);
    return true;
}

extern pddiDisplayInfo pmtlDisplayInfo[1];

pddiDisplayInfo* pmtlDisplay::GetDisplayInfo(void)   { return &pmtlDisplayInfo[0]; }
unsigned pmtlDisplay::GetFreeTextureMem()            { return unsigned(-1); }
unsigned pmtlDisplay::GetBufferMask()                { return ~0U; }
int pmtlDisplay::GetHeight()                         { return winHeight; }
int pmtlDisplay::GetWidth()                          { return winWidth; }
int pmtlDisplay::GetDepth()                          { return winBitDepth; }
pddiDisplayMode pmtlDisplay::GetDisplayMode(void)    { return mode; }
int pmtlDisplay::GetNumColourBuffer(void)            { return 2; }

void pmtlDisplay::GetGamma(float* r, float* g, float* b)
{
    *r = gammaR;
    *g = gammaG;
    *b = gammaB;
}

void pmtlDisplay::SetGamma(float r, float g, float b)
{
    gammaR = r;
    gammaG = g;
    gammaB = b;
}

static bool s_antialiasingSet = false;  // the game's setting has arrived (the display's 4x is only a default)

void pmtlSetAntialiasing(int samples)
{
    s_antialiasingSet = true;
    if(s_display)
        s_display->SetAntialiasing(samples);
}

void pmtlDisplay::SetAntialiasing(int samples)
{
    const char* e = getenv("SHAR_MSAA");     // overrides the setting
    msaaRequested = e ? atoi(e) : samples;
}

void pmtlDisplay::BeginFrameTarget(void)
{
    if(g_pmtl)
    {
        g_pmtl->SetSamples(msaaRequested);
        if(s_antialiasingSet)
            g_pmtl->ReportSamples();
    }
}

// the texture-filtering settings changed (gldisplay.cpp pglSetTextureFiltering)
void pmtlSetTextureFiltering(bool mipmaps, float anisotropy)
{
    if(s_display)
        s_display->GetPipeline()->SetTextureFiltering(mipmaps, anisotropy);
}

void pmtlPostProcessScene()
{
    if(s_display)
        s_display->PostProcess(PGL_POST_SCENE);
}

// as the GL renderer: the multisampled scene is resolved (the GUI layer is drawn single-sampled), then the user's
// post-processing passes run (mtlpost.mm)
void pmtlDisplay::PostProcess(int stage)
{
    if(!g_pmtl)
        return;
    g_pmtl->ResolveTarget();
    pmtlPostRun(stage, &pipeline);
}

// SHAR_SHOT_EVERY=<seconds>: shot_<n>.png as the GL renderer's (gldisplay.cpp), read back a frame or two later
void pglSavePNG(const char* path, int w, int h, const unsigned char* rgbaBottomUp);

static void SaveShot(const unsigned char* rgba, int w, int h)
{
    static int n = 0;
    unsigned char* flipped = (unsigned char*)malloc((size_t)w * h * 4);
    if(!flipped)
        return;
    for(int y = 0; y < h; y++)
        memcpy(flipped + (size_t)(h - 1 - y) * w * 4, rgba + (size_t)y * w * 4, (size_t)w * 4);
    char path[64];
    sprintf(path, "shot_%03d.png", n++);
    pglSavePNG(path, w, h, flipped);
    free(flipped);
}

static void MaybeScreenshot()
{
    static int every = -1;
    static unsigned last = 0;
    if(every < 0)
    {
        const char* e = getenv("SHAR_SHOT_EVERY");
        every = e ? atoi(e) : 0;
    }
    if(every <= 0)
        return;
    unsigned now = SDL_GetTicks();
    if(now - last < (unsigned)every * 1000)
        return;
    last = now;
    g_pmtl->RequestReadback(SaveShot);
}

void pmtlDisplay::SwapBuffers()
{
    s_display = this;
    if(!g_pmtl)
        return;
    PostProcess(PGL_POST_FINAL);
    MaybeScreenshot();
    g_pmtl->Present(gammaR, window);

    // the window is resizable: follow its size
    int w, h;
    SDL_Metal_GetDrawableSize(window, &w, &h);
    if(w > 0 && h > 0)
    {
        // the size and mode on screen (InitDisplay sets winWidth too, so it can't tell what was last logged; the
        // hidden start-up window isn't the game's size)
        static int s_loggedW = 0, s_loggedH = 0;
        static pddiDisplayMode s_loggedMode = PDDI_DISPLAY_WINDOW;
        if((w != s_loggedW || h != s_loggedH || mode != s_loggedMode) && !(SDL_GetWindowFlags(window) & SDL_WINDOW_HIDDEN))
        {
            fprintf(stderr, "PDDI: drawing at %dx%d (%s)\n", w, h, mode == PDDI_DISPLAY_FULLSCREEN ? "exclusive fullscreen" :
                    mode == PDDI_DISPLAY_FULLSCREEN_DESKTOP ? "borderless" : "window");
            s_loggedW = w;
            s_loggedH = h;
            s_loggedMode = mode;
        }
        winWidth = w;
        winHeight = h;
        g_pmtl->SetSize(w, h);
    }
}

// Not implemented, as in the Vulkan renderer (the game never calls it). pmtlCore's readback arrives a
// frame or two later through a callback; this interface wants the pixels at once.
unsigned pmtlDisplay::Screenshot(pddiColour* buffer, int nBytes)
{
    assert(0 && "PDDI: pddiDisplay::ScreenShot() - Not implemented on Metal.");
    return 0;
}

void pmtlDisplay::BeginTiming()
{
    gettimeofday(&beginTime, NULL);
}

float pmtlDisplay::EndTiming()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (float)(tv.tv_sec - beginTime.tv_sec) * 1e3 + (float)(tv.tv_usec - beginTime.tv_usec) * 1e-3;
}

// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: Metal renderer materials: glmat.hpp's classes drawing through pmtlPipeline (keep the two in step)
//=============================================================================


#ifndef _MTLMAT_HPP_
#define _MTLMAT_HPP_

#include <pddi/pddi.hpp>
#include <pddi/base/baseshader.hpp>
#include <pddi/mtl/mtlcon.hpp>
#include <pddi/mtl/mtlpipeline.hpp>
#include <pddi/gl/glcustom.hpp>
class pmtlTexture;

const int pmtlMaxPasses = 1;

struct pmtlTextureEnv
{
    bool enabled;
    pmtlTexture* texture;

    int uvSet;
    pddiTextureGen texGen;
    pddiUVMode uvMode;
    pddiFilterMode filterMode;

    bool alphaTest;
    pddiBlendMode alphaBlendMode;
    pddiCompareMode alphaCompareMode;
    float alphaRef;

    bool lit;
    bool twoSided;
    pddiShadeMode shadeMode;
    pddiColour diffuse;
    pddiColour specular;
    pddiColour ambient;
    pddiColour emissive;
    float shininess;
};

// Linux port: the shader names map to these classes as in the D3D8 pddi (pglInstallShaders, gldev.cpp); each draws
// with one of the pipeline's programs (pglProgramType, glpipeline.hpp)
class pmtlMat : public pddiBaseShader
{
public:
    pmtlMat(pmtlContext*, int program = 0);
    ~pmtlMat();

    static pddiShadeColourTable colourTable[];
    static pddiShadeTextureTable textureTable[];
    static pddiShadeIntTable intTable[];
    static pddiShadeFloatTable floatTable[];

    const char* GetType(void);
    int         GetPasses(void);
    void        SetPass(int pass);

    pddiShadeTextureTable* GetTextureTable(void) { return textureTable;}
    pddiShadeIntTable*     GetIntTable(void)     { return intTable;}
    pddiShadeFloatTable*   GetFloatTable(void)   { return floatTable;}
    pddiShadeColourTable*  GetColourTable(void)  { return colourTable;}

    // texture
    void SetTexture(pddiTexture* texture);
    void SetUVMode(int mode);
    void SetFilterMode(int mode);

    // shading
    void SetShadeMode(int shade);
    void SetTwoSided(int twoSided);

    // lighting
    void EnableLighting(int);

    void SetDiffuse(pddiColour colour);
    void SetAmbient(pddiColour colour);
    void SetEmissive(pddiColour);
    void SetEmissiveAlpha(int alpha);
    void SetSpecular(pddiColour);
    void SetShininess(float power);

    // alpha blending
    void SetBlendMode(int mode);
    void EnableAlphaTest(int);
    void SetAlphaCompare(int compare);
    void SetAlphaRef(float ref);

    // Linux port: HoverCarRefraction (geometryvehicle.cpp) sets these on the hover car's simple materials, as on the
    // Xbox's refract ones: a blend >= 0 draws them refracting (the Xbox's d3dRefractVertexShader)
    void SetHoverRefractionIndex(float index);
    void SetHoverRefractionBlend(float blend);

    int  CountDevPasses(void);
    virtual void SetDevPass(unsigned);

    // Linux port: what user material shaders (glcustom.cpp) are matched by: the pddi shader type the art asked for
    // ("spheremap", or a name only a custom shader knows), the material's own name and the art file it came from
    // (both set by p3d's shader loader)
    void SetTypeName(const char* name);
    void SetMaterialName(const char* name, const char* file);
    const char* MaterialName() const { return materialName ? materialName : "-"; }
    const char* FileName() const { return fileName ? fileName : "-"; }
    // the art's painted tree shadows ("treeshadow_m", "deadtree_shadow_m", ...: decals in the world meshes under
    // the large trees), not drawn while the sun casts the real ones
    bool BakedTreeShadow() const { return bakedTreeShadow; }

protected:
    // the pipeline material and GL state for a draw pass (the standard part; shader kinds add theirs and set it)
    void SetupStandard(pmtlPipeline::Material& m, unsigned renderPass);
    void LookUpCustomShaders(void);     // when the user material shaders' rules or files were reloaded

    pmtlContext* context;
    int program;
    int pass;
    char typeName[32];
    char* materialName;
    char* fileName;
    bool bakedTreeShadow;
    int customSlots[pglMaxMaterialPasses];  // a pipeline custom program per pass (-1: built-in)
    int customPasses;
    unsigned customGeneration;
    pmtlTextureEnv texEnv[pmtlMaxPasses];
    float hoverRefractIndex;
    float hoverRefractBlend;    // < 0: not refracting
};

// "environment", "spheremap" (d3dReflShader): the base texture plus a reflection map looked up with the camera-space
// reflection vector, scaled by the environment blend colour
class pmtlReflectionMat : public pmtlMat
{
public:
    pmtlReflectionMat(pmtlContext*);
    ~pmtlReflectionMat();

    static pddiShadeColourTable colourTable[];
    static pddiShadeTextureTable textureTable[];

    const char* GetType(void);
    pddiShadeTextureTable* GetTextureTable(void) { return textureTable;}
    pddiShadeColourTable*  GetColourTable(void)  { return colourTable;}

    void SetReflectionMap(pddiTexture* texture);
    void SetEnvBlend(pddiColour colour);

    void SetDevPass(unsigned);

private:
    pmtlTexture* reflectionMap;
    pddiColour envBlend;
};

// "refract" (the PS2 pddi's ps2RefractionShader; installed for mods' RefractionShaderSupport): the frame drawn so
// far, looked up where the surface's normal bends it to, times the refraction colour; the base texture is unused
class pmtlRefractionMat : public pmtlMat
{
public:
    pmtlRefractionMat(pmtlContext*);

    static pddiShadeColourTable colourTable[];
    static pddiShadeFloatTable floatTable[];

    const char* GetType(void);
    pddiShadeColourTable* GetColourTable(void) { return colourTable;}
    pddiShadeFloatTable*  GetFloatTable(void)  { return floatTable;}

    void SetRefractionColour(pddiColour colour);
    void SetRefractionIndex(float index);
    void SetRefractionBlend(float blend);   // the PS2's simple-shader fallback only: kept, unused

    void SetDevPass(unsigned);

private:
    pddiColour refractColour;
    float refractIndex;
    float refractBlend;
};

// "error" (d3dErrorShader): drawn for shaders a file names but does not contain; lit, pink emissive, no texture
class pmtlErrorMat : public pmtlMat
{
public:
    pmtlErrorMat(pmtlContext*);
    const char* GetType(void);
    void SetDevPass(unsigned);
};

#endif

// macOS port: SPIR-V -> Metal Shading Language for the Metal renderer (see ../glslang/shar_glslang.h). Part of
// libshar_glslang: SPIRV-Cross allocates with C++ new as glslang does. A file of its own because glslang and
// SPIRV-Cross each bring a spirv.hpp.

#include "../glslang/shar_glslang.h"

#include "spirv_msl.hpp"

#include <stdlib.h>
#include <string.h>
#include <string>
#include <unordered_set>
#include <vector>

#define SHAR_EXPORT extern "C" __attribute__((visibility("default")))

using namespace spirv_cross;

// only what the function uses (the rest is left out of its arguments). The index is the binding (decoration
// binding), or what the compiler was told (push constants).
static void AddResource(std::vector<shar_msl_resource>& out, CompilerMSL& compiler,
                        const std::unordered_set<VariableID>& active, const Resource& r, int kind)
{
    if(active.find(r.id) == active.end())
        return;
    shar_msl_resource res;
    memset(&res, 0, sizeof(res));
    strncpy(res.name, r.name.c_str(), sizeof(res.name) - 1);
    res.kind = kind;
    res.set = res.binding = -1;
    res.buffer = res.texture = res.sampler = -1;
    int index = SHAR_MSL_PUSH_BUFFER;
    if(kind != SHAR_MSL_PUSH_CONSTANTS)
    {
        res.set = (int)compiler.get_decoration(r.id, spv::DecorationDescriptorSet);
        res.binding = (int)compiler.get_decoration(r.id, spv::DecorationBinding);
        index = res.binding;
    }
    switch(kind)
    {
        case SHAR_MSL_SAMPLED_TEXTURE:
            res.texture = index;
            res.sampler = compiler.get_type(r.type_id).image.ms ? -1 : index;   // multisampled: fetched, no sampler
            break;
        case SHAR_MSL_TEXTURE:
        case SHAR_MSL_STORAGE_TEXTURE:
            res.texture = index;
            break;
        case SHAR_MSL_SAMPLER:
            res.sampler = index;
            break;
        default:
            res.buffer = index;
            break;
    }
    out.push_back(res);
}

SHAR_EXPORT int shar_msl_compile(const unsigned* words, size_t count, int stage, const shar_msl_options* options,
                                 shar_msl_shader* result)
{
    memset(result, 0, sizeof(*result));
    shar_msl_options none;
    memset(&none, 0, sizeof(none));
    if(!options)
        options = &none;
    const spv::ExecutionModel model = stage == 0 ? spv::ExecutionModelVertex : stage == 1 ?
                                      spv::ExecutionModelFragment : spv::ExecutionModelGLCompute;
    std::string log;
    bool ok = false;
    try
    {
        CompilerMSL compiler(words, count);

        int version = options->mslVersion > 0 ? options->mslVersion : SHAR_MSL_DEFAULT_VERSION;
        CompilerMSL::Options msl = compiler.get_msl_options();
        msl.platform = CompilerMSL::Options::macOS;
        msl.set_msl_version(version / 100, version % 100);
        msl.enable_decoration_binding = true;       // Metal index = the SPIR-V binding
        msl.enable_point_size_builtin = options->pointSize != 0;
        compiler.set_msl_options(msl);

        CompilerGLSL::Options common = compiler.get_common_options();
        common.vertex.flip_vert_y = options->flipVertexY != 0;
        common.vertex.fixup_clipspace = false;      // z is 0..1 already (PVK)
        compiler.set_common_options(common);

        // push constants have no binding: a buffer index of their own
        MSLResourceBinding push;
        push.stage = model;
        push.desc_set = kPushConstDescSet;
        push.binding = kPushConstBinding;
        push.msl_buffer = SHAR_MSL_PUSH_BUFFER;
        compiler.add_msl_resource_binding(push);

        ShaderResources resources = compiler.get_shader_resources();

        if(stage == 0 && options->invariantPosition)
        {
            for(const BuiltInResource& b : resources.builtin_outputs)
            {
                if(b.builtin != spv::BuiltInPosition)
                    continue;
                const SPIRType& type = compiler.get_type(b.resource.base_type_id);
                bool member = false;
                if(type.basetype == SPIRType::Struct)
                {
                    for(unsigned m = 0; m < (unsigned)type.member_types.size(); m++)
                    {
                        if(compiler.has_member_decoration(type.self, m, spv::DecorationBuiltIn) &&
                           compiler.get_member_decoration(type.self, m, spv::DecorationBuiltIn) == spv::BuiltInPosition)
                        {
                            compiler.set_member_decoration(type.self, m, spv::DecorationInvariant);
                            member = true;
                        }
                    }
                }
                if(!member)
                    compiler.set_decoration(b.resource.id, spv::DecorationInvariant);
            }
        }

        std::string source = compiler.compile();
        result->source = strdup(source.c_str());

        // MSL has no function called main: the entry point is renamed (main0)
        std::string entry = compiler.get_cleansed_entry_point_name("main", model);
        strncpy(result->entry, entry.c_str(), sizeof(result->entry) - 1);

        std::vector<shar_msl_resource> out;
        std::unordered_set<VariableID> active = compiler.get_active_interface_variables();
        for(const Resource& r : resources.uniform_buffers)
            AddResource(out, compiler, active, r, SHAR_MSL_UNIFORM_BLOCK);
        for(const Resource& r : resources.storage_buffers)
            AddResource(out, compiler, active, r, SHAR_MSL_STORAGE_BUFFER);
        for(const Resource& r : resources.push_constant_buffers)
            AddResource(out, compiler, active, r, SHAR_MSL_PUSH_CONSTANTS);
        for(const Resource& r : resources.acceleration_structures)
            AddResource(out, compiler, active, r, SHAR_MSL_ACCELERATION_STRUCTURE);
        for(const Resource& r : resources.sampled_images)
            AddResource(out, compiler, active, r, SHAR_MSL_SAMPLED_TEXTURE);
        for(const Resource& r : resources.separate_images)
            AddResource(out, compiler, active, r, SHAR_MSL_TEXTURE);
        for(const Resource& r : resources.separate_samplers)
            AddResource(out, compiler, active, r, SHAR_MSL_SAMPLER);
        for(const Resource& r : resources.storage_images)
            AddResource(out, compiler, active, r, SHAR_MSL_STORAGE_TEXTURE);
        result->resources = (shar_msl_resource*)calloc(out.empty() ? 1 : out.size(), sizeof(shar_msl_resource));
        for(size_t i = 0; i < out.size(); i++)
            result->resources[result->resourceCount++] = out[i];

        if(stage == 0)
        {
            for(const Resource& r : resources.stage_inputs)
            {
                if(active.find(r.id) == active.end())
                    continue;
                unsigned location = compiler.get_decoration(r.id, spv::DecorationLocation);
                if(location < 32)
                    result->inputMask |= 1u << location;
            }
        }
        for(spv::Capability c : compiler.get_declared_capabilities())
            if(c == spv::CapabilityRayQueryKHR)
                result->rayQuery = 1;
        ok = true;
    }
    catch(const std::exception& e)
    {
        log = e.what();
    }
    catch(...)
    {
        log = "SPIRV-Cross failed";
    }
    if(!ok)
        result->log = strdup(log.empty() ? "SPIRV-Cross failed" : log.c_str());
    return ok ? 1 : 0;
}

SHAR_EXPORT void shar_msl_free(shar_msl_shader* result)
{
    free(result->source);
    free(result->resources);
    free(result->log);
    memset(result, 0, sizeof(*result));
}

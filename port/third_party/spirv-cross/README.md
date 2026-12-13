SPIRV-Cross (KhronosGroup/SPIRV-Cross, tag vulkan-sdk-1.4.341.0, the glslang copy's SDK), Apache-2.0 OR MIT: LICENSE
and LICENSES/.
Only what SPIR-V -> Metal Shading Language needs: the core, the parser, the GLSL backend the MSL one derives from and
the MSL backend; no C interface, HLSL, C++ or reflection backends, no command-line tool.
shar_msl.cpp (macOS port) wraps it for the Metal renderer; built into libshar_glslang on macOS only, interface in
../glslang/shar_glslang.h.

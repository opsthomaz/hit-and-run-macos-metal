// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL
// was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//=============================================================================
// macOS port: user post-processing shaders on the Metal renderer (mtlpost.mm; as vk/vkpost.hpp and gl/glpost.hpp)
//=============================================================================

#ifndef _MTLPOST_HPP_
#define _MTLPOST_HPP_

#include <pddi/gl/glpost.hpp>       // pglPostStage

class pmtlPipeline;

// the stage's passes over the frame (the scene stage before the GUI layer, the final one before presenting)
void pmtlPostRun(int stage, pmtlPipeline* pipeline);

#endif

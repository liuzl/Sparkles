#pragma once
/*
 * SparklesBackend & BackendFactory Adapter for Muse-Glimmer-1.5-30B (`--arch glimmer`).
 */

#include "core/sparkles_backend.h"
#include "core/sparkles_registry.h"

#include <memory>

namespace sparkles {

std::unique_ptr<BackendFactory> make_glimmer_backend_factory();

} /* namespace sparkles */

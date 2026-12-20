#pragma once
/*
 * SparklesBackend & BackendFactory Adapter for Mistral 5 (Nano & Flash).
 */

#include "core/sparkles_backend.h"
#include "core/sparkles_registry.h"

#include <memory>

namespace sparkles {

std::unique_ptr<BackendFactory> make_m5_backend_factory();

} /* namespace sparkles */

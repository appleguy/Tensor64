#pragma once

#include "ggml-backend.h"
#include "llama.h"
#include <cstdlib>

namespace t64 {
inline void backend_init() {
    // Set T64_GGML_BACKEND_DIR to an isolated backend directory for constrained routes.
    // The normal WRX run leaves it unset so llama.cpp loads the admitted CUDA backend.
    const char * restricted = std::getenv("T64_GGML_BACKEND_DIR");
    if (restricted && *restricted) ggml_backend_load_all_from_path(restricted);
    llama_backend_init();
}
} // namespace t64

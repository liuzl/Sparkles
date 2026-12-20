/*
 * Backend Registry & --arch Dispatch Implementation.
 */

#include "core/sparkles_registry.h"

#ifdef SPARKLES_ENABLE_QWEN4
#include "models/qwen4/qwen4_backend.h"
#endif
#ifdef SPARKLES_ENABLE_INKLING2
#include "models/inkling2/inkling2_backend.h"
#endif
#ifdef SPARKLES_ENABLE_M5
#include "models/m5/m5_backend.h"
#endif
#ifdef SPARKLES_ENABLE_GLIMMER
#include "models/glimmer/glimmer_backend.h"
#endif

#include <mutex>

namespace sparkles {

BackendRegistry& BackendRegistry::instance() {
    static BackendRegistry reg;
    return reg;
}

void BackendRegistry::register_factory(std::unique_ptr<BackendFactory> factory) {
    if (!factory) return;
    const std::string name = factory->arch_name();
    for (const auto& existing : factories_) {
        if (existing->arch_name() == name) {
            return;
        }
    }
    factories_.push_back(std::move(factory));
}

const BackendFactory* BackendRegistry::find(const std::string& arch) const {
    for (const auto& f : factories_) {
        if (arch == f->arch_name()) {
            return f.get();
        }
    }
    return nullptr;
}

std::string BackendRegistry::available_arches_csv() const {
    std::string out;
    for (size_t i = 0u; i < factories_.size(); ++i) {
        if (i > 0u) out += ", ";
        out += factories_[i]->arch_name();
    }
    return out.empty() ? "(none)" : out;
}

const BackendFactory* BackendRegistry::resolve(const std::string& arch_arg,
                                               const std::string& model_path,
                                               std::string& err) const {
    err.clear();
    if (factories_.empty()) {
        err = "No model backends were compiled into this binary";
        return nullptr;
    }

    if (!arch_arg.empty() && arch_arg != "auto") {
        const BackendFactory* f = find(arch_arg);
        if (!f) {
            err = "Unknown --arch '" + arch_arg + "' (available: " + available_arches_csv() + ")";
            return nullptr;
        }
        return f;
    }

    /* --arch auto: probe registered backends against model_path */
    if (!model_path.empty()) {
        std::vector<const BackendFactory*> matches;
        for (const auto& f : factories_) {
            if (f->can_load_model(model_path)) {
                matches.push_back(f.get());
            }
        }
        if (matches.size() == 1u) {
            return matches[0];
        }
        if (matches.size() > 1u) {
            err = "Ambiguous model format for '" + model_path + "'; pass --arch explicitly (available: " +
                  available_arches_csv() + ")";
            return nullptr;
        }
    }

    /* Backwards-compatible fallback: if a single backend is compiled in (or qwen4 is registered), use it */
    if (factories_.size() == 1u) {
        return factories_[0].get();
    }
    if (const BackendFactory* q4 = find("qwen4")) {
        return q4;
    }
    err = "Could not auto-detect --arch for '" + model_path + "' (available: " + available_arches_csv() + ")";
    return nullptr;
}

void register_builtin_backends() {
    static std::once_flag once;
    std::call_once(once, []() {
        auto& reg = BackendRegistry::instance();
#ifdef SPARKLES_ENABLE_QWEN4
        reg.register_factory(make_qwen4_backend_factory());
#endif
#ifdef SPARKLES_ENABLE_INKLING2
        reg.register_factory(make_inkling2_backend_factory());
#endif
#ifdef SPARKLES_ENABLE_M5
        reg.register_factory(make_m5_backend_factory());
#endif
#ifdef SPARKLES_ENABLE_GLIMMER
        reg.register_factory(make_glimmer_backend_factory());
#endif
    });
}

} /* namespace sparkles */

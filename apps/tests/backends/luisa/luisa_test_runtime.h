#pragma once
/********************************************************************
 * @file luisa_test_runtime.h
 * @brief Shared test fixture for the luisa backend tests.
 *
 * `test_runtime()` lazily initialises the process-wide LC runtime (the first test
 * to touch the GPU does it) and `UIPC_TEST_PROGRAM_PATH` resolves the real
 * executable path LC needs to find its runtime/builtin data.
 *
 * The runtime is torn down explicitly by the `zzz_runtime_shutdown` case in its
 * own translation unit, which must be *last* — see that file for why.
 *********************************************************************/
#include "luisa_test_shim.h"

#include <luisa_device/luisa_device.h>

#include <cstdlib>

namespace lud = uipc::backend::luisa::luisa_device;

#if defined(UIPC_LUISA_TESTS_STANDALONE)
#define UIPC_TEST_PROGRAM_PATH ::uipc_luisa_test::program_path()
#else
#define UIPC_TEST_PROGRAM_PATH lud::default_program_path()
#endif

namespace uipc_luisa_test
{
/**
 * @brief LC backend a test should run on.
 *
 * Defaults to "cuda", which is what the backend was ported against. Setting
 * `UIPC_LUISA_BACKEND=dx|vk|...` re-targets the *whole* binary without a rebuild, which
 * is how the same suite is A/B-ed against the other LC devices (report.md). It is the
 * same knob the engine honours (`SimEngine::init_device`), so the device-level cases
 * here and the engine-level cases in the same binary always agree.
 */
inline const char* test_backend()
{
    if(const char* env = std::getenv("UIPC_LUISA_BACKEND");
       env != nullptr && env[0] != '\0')
    {
        return env;
    }
    return "cuda";
}

/// Process-wide runtime accessor; initialises on first use.
/// `backend == nullptr` means "whatever test_backend() says".
inline lud::Runtime& test_runtime(const char* backend = nullptr)
{
    auto& rt = lud::Runtime::instance();
    if(!rt.initialized())
    {
        rt.init(backend == nullptr ? test_backend() : backend,
                UIPC_TEST_PROGRAM_PATH);
    }
    return rt;
}
}// namespace uipc_luisa_test

/// Short spelling for test bodies.
using uipc_luisa_test::test_runtime;

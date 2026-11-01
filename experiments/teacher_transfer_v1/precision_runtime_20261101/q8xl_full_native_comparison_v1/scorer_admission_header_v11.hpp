#pragma once

// Windows-native Tensor64 SCO-301 GPU admission. This header is *only* used
// by the distinct C1 post-trained teacher scorer binary, never general llama.cpp.
// The existing trusted native supervisor owns GPU admission and atomic leases.
//
// The required Python gate is executed IN THE SAME PROCESS that loads model
// weights. Thus os.getppid() must match the actual supervisor direct-child PID.
// A parent wrapper checking a lease then launching an unverified C++ child is
// expressly forbidden. This is fail-closed and has no GPU fallback mode.

#include <Python.h>

#include <filesystem>
#include <stdexcept>
#include <string>

namespace t64_posttrained_admission {

inline void verify_or_throw(const std::string& receipt, const std::string& sha256) {
    if (receipt.empty() || sha256.size() != 64) {
        throw std::runtime_error("SCO-301 GPU launch needs supervisor-pinned receipt and digest");
    }
    if (Py_IsInitialized()) {
        throw std::runtime_error("unexpected ambient Python interpreter before GPU gate");
    }
    Py_Initialize();
    if (!Py_IsInitialized()) {
        throw std::runtime_error("Python312 admission verifier initialization failed");
    }
    PyObject* scope = PyDict_New();
    if (!scope) {
        Py_Finalize();
        throw std::runtime_error("cannot allocate isolated admission globals");
    }
    PyObject* builtins = PyEval_GetBuiltins();  // borrowed
    PyDict_SetItemString(scope, "__builtins__", builtins);
    PyObject* path_value = PyUnicode_FromString(receipt.c_str());
    PyObject* sha_value = PyUnicode_FromString(sha256.c_str());
    if (!path_value || !sha_value) {
        Py_XDECREF(path_value);
        Py_XDECREF(sha_value);
        Py_DECREF(scope);
        Py_Finalize();
        throw std::runtime_error("failed to pass admitted receipt to in-process verifier");
    }
    PyDict_SetItemString(scope, "_t64_receipt_path", path_value);
    PyDict_SetItemString(scope, "_t64_receipt_sha256", sha_value);
    Py_DECREF(path_value);
    Py_DECREF(sha_value);

    // The file is the exact existing SCO-301 model-side gate from WRX80.
    // Recheck its bytes *before importing or executing* it. The trusted gate
    // verifies receipt schema, fresh event window, UUID, atomic lease ID and
    // row digest, current parent PID and supervisor/spec SHA bindings.
    constexpr const char* gate = R"T64G(
import hashlib
import importlib.util
import pathlib
import os

_t64_gate_path = pathlib.Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit\lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py")
assert _t64_gate_path.is_file() and not _t64_gate_path.is_symlink(), "WRX gate path missing or changed"
assert hashlib.sha256(_t64_gate_path.read_bytes()).hexdigest() == "d357c48b3b9c536012bccb37344820a7c3430f217084bc039a84685ea7658354", "WRX gate source hash drift"
assert os.environ.get("T64_WRX_ADMITTED_RECEIPT_PATH","") == _t64_receipt_path, "CLI receipt differs from supervisor environment"
assert os.environ.get("T64_WRX_ADMITTED_RECEIPT_SHA256","").lower() == _t64_receipt_sha256.lower(), "CLI hash differs from supervisor environment"
_t64_spec = importlib.util.spec_from_file_location("t64_sco301_pinned_gate", str(_t64_gate_path))
assert _t64_spec is not None and _t64_spec.loader is not None
_t64_gate_module = importlib.util.module_from_spec(_t64_spec)
_t64_spec.loader.exec_module(_t64_gate_module)
_t64_result = _t64_gate_module.verify_cuda_gate(
    pathlib.Path(_t64_receipt_path), _t64_receipt_sha256, "cuda:0", expected_issue_id="SCO-301")
assert _t64_result["gpu_index"] == 1 and _t64_result["gpu_uuid"] == "GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9" and _t64_result["lease_id"].startswith("SCO-301-")
)T64G";
    PyObject* result = PyRun_StringFlags(gate, Py_file_input, scope, scope, nullptr);
    if (!result) {
        // Return only the trusted verifier's error, no credential or full env.
        PyErr_Print();
        Py_DECREF(scope);
        Py_Finalize();
        throw std::runtime_error("SCO-301 in-process GPU admission rejected");
    }
    Py_DECREF(result);
    Py_DECREF(scope);
    if (Py_FinalizeEx() != 0) {
        throw std::runtime_error("SCO-301 admission runtime finalization failed");
    }
}
}  // namespace t64_posttrained_admission

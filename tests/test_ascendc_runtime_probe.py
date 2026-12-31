"""Check diagnostic process outcomes without requiring CANN or an NPU."""

import importlib.util
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_ascendc_runtime.py"
SPEC = importlib.util.spec_from_file_location("ascendc_runtime_probe", SCRIPT)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def _run(tmp_path, program, timeout=5, loader_debug=False):
    return PROBE.run_child(
        [sys.executable, "-u", "-X", "faulthandler", "-c", program,
         str(tmp_path / "worker.json"), str(tmp_path / "late-marker")],
        report_path=tmp_path / "worker.json", log_path=tmp_path / "worker.log",
        cwd=tmp_path, timeout=timeout, loader_debug=loader_debug,
    )


@pytest.mark.parametrize("body_ok,exit_code,passed", [
    (True, 0, True), (False, 0, False), (True, 7, False),
])
def test_whole_process_result(tmp_path, body_ok, exit_code, passed):
    program = (
        "import json,sys; from pathlib import Path; "
        f"Path(sys.argv[1]).write_text(json.dumps({{'body_ok': {body_ok!r}}})); "
        f"raise SystemExit({exit_code})"
    )
    result = _run(tmp_path, program)
    assert result["passed"] is passed
    assert result["returncode"] == exit_code


def test_successful_exit_without_completion_report_fails(tmp_path):
    result = _run(tmp_path, "pass")
    assert result["returncode"] == 0
    assert result["body_ok"] is False
    assert result["passed"] is False


@pytest.mark.parametrize("loader_debug", [False, True])
def test_sigsegv_after_completed_body_fails(tmp_path, loader_debug):
    program = (
        "import json,os,resource,signal,sys; from pathlib import Path; "
        "resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
        "Path(sys.argv[1]).write_text(json.dumps({'body_ok':True})); "
        "os.kill(os.getpid(),signal.SIGSEGV)"
    )
    result = _run(tmp_path, program, loader_debug=loader_debug)
    assert result["body_ok"] is True
    assert result["passed"] is False
    assert result["returncode"] == -signal.SIGSEGV
    assert result["signal"] == "SIGSEGV"
    assert result["loader_debug"] is loader_debug

    if loader_debug and platform.libc_ver()[0] == "glibc":
        assert Path(result["loader_log"]).is_file()

    assert not list(tmp_path.glob("core*"))


@pytest.mark.skipif(platform.libc_ver()[0] != "glibc", reason="This trace requires glibc.")
def test_loader_debug_records_finalizers_without_changing_parent_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LD_DEBUG", "parent-setting")
    monkeypatch.setenv("LD_DEBUG_OUTPUT", str(tmp_path / "parent-setting"))
    before = {key: os.environ.get(key) for key in ("LD_DEBUG", "LD_DEBUG_OUTPUT")}
    program = (
        "import json,sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps({'body_ok':True}))"
    )
    result = _run(tmp_path, program, loader_debug=True)
    assert result["passed"] is True
    assert result["pid"] > 0
    assert result["loader_debug"] is True
    assert result["loader_log"] == str(tmp_path / f"loader.{result['pid']}")
    assert "calling fini" in Path(result["loader_log"]).read_text()
    assert {key: os.environ.get(key) for key in before} == before
    assert not list(tmp_path.glob("parent-setting*"))


def test_timeout_terminates_child_process_group(tmp_path):
    grandchild = (
        "import signal,sys,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(0.7); "
        "Path(sys.argv[1]).write_text('still running')"
    )
    program = (
        "import json,subprocess,sys,time; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps({'body_ok':True})); "
        f"subprocess.Popen([sys.executable,'-c',{grandchild!r},sys.argv[2]]); "
        "time.sleep(30)"
    )
    result = _run(tmp_path, program, timeout=0.2)
    assert result["timed_out"] is True
    assert result["passed"] is False
    assert result["returncode"] != 0
    time.sleep(0.8)
    assert not (tmp_path / "late-marker").exists()


def _source():
    prefix = (
        '// support helper remains\nextern "C" __global__ __aicore__ void test_kernel(\n'
        '    GM_ADDR x, int64_t size\n) {'
    )
    suffix = (
        '\n}\nextern "C" int launch_test(int64_t x, aclrtStream stream) {\n'
        '    test_kernel<<<1, nullptr, stream>>>((GM_ADDR)(uintptr_t)x, 17);\n}\n'
    )
    body = "\n" + PROBE.TASK + PROBE.CUBE + PROBE.GUARD + "    TPipe pipe;\n    store(x);\n"

    return prefix, body, suffix


def test_empty_transform_keeps_device_abi_and_host_wrapper():
    prefix, body, suffix = _source()
    actual = PROBE.empty_source(prefix + body + suffix)
    assert actual == prefix + "\n" + PROBE.TASK + PROBE.CUBE + PROBE.GUARD + suffix


@pytest.mark.parametrize("invalid", ["duplicate", "other_launcher", "missing_task"])
def test_empty_transform_rejects_ambiguous_source(invalid):
    prefix, body, suffix = _source()
    source = prefix + body + suffix

    if invalid == "duplicate":
        source *= 2
    elif invalid == "other_launcher":
        source = source.replace("launch_test", "launch_other")
    else:
        source = source.replace(PROBE.TASK, "")

    with pytest.raises(ValueError):
        PROBE.empty_source(source)


def test_help_needs_only_standard_library():
    result = subprocess.run(
        [sys.executable, "-S", str(SCRIPT), "--help"],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr
    assert "--ntops-repo" in result.stdout
    assert "--loader-debug" in result.stdout
    assert "--native-stack" in result.stdout
    assert PROBE.DEFAULT_STAGES == ("torch", "import", "load", "launch")
    assert "compile" in PROBE.STAGES


def _add_arrangement(x, y, out):
    return tuple(tensor.tile((256,)) for tensor in (x, y, out))


def _add_application(x, y, out):
    out = x + y  # noqa: F841


def test_empty_transform_accepts_real_ascendc_add_source():
    import ninetoothed as nt
    from ninetoothed.compiler import lower

    assert Path(nt.__file__).resolve().is_relative_to(SCRIPT.parents[1] / "src")
    artifact = lower(
        _add_arrangement,
        _add_application,
        tuple(nt.Tensor(shape=(17,), dtype=nt.float32) for _ in range(3)),
        backend="ascendc",
        kernel_name="runtime_probe_transform",
    )
    source = artifact.primary_source
    transformed = PROBE.empty_source(source)
    launcher = '\nextern "C" int launch_runtime_probe_transform('
    assert transformed[transformed.index(launcher):] == source[source.index(launcher):]
    assert "TPipe nt_scalar_pipe" not in transformed


def test_compile_only_barrier_stops_real_materializer_before_cdll(tmp_path, monkeypatch):
    import ninetoothed as nt
    from ninetoothed.backends.materializers import native
    from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest, cache

    compilation = DEFAULT_COMPILER.compile(CompileRequest(
        arrangement=_add_arrangement, application=_add_application,
        tensors=tuple(nt.Tensor(shape=(17,), dtype=nt.float32) for _ in range(3)),
        backend="ascendc", kernel_name="compile_barrier", max_num_configs=1,
    ))
    monkeypatch.setattr(cache, "_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(cache, "compilation_cache_key", lambda *args, **kwargs: "barrier")
    monkeypatch.setattr(cache, "compilation_toolchain_identity", lambda compilation: {
        "ascendc": {"available": True, "path": "fake-ccec", "arch": "dav-c220"}})
    report = {"native_bindings_skipped": 0}
    milestones = []
    monkeypatch.setattr(native, "_bind_native_function", PROBE.compile_only_binder(
        report, milestones.append))

    def unexpected_cdll(*args, **kwargs):
        pytest.fail("Compile-only diagnostic must not invoke CDLL.")

    def fake_compile(source, library, **kwargs):
        assert source.is_file()
        library.write_bytes(b"diagnostic fake compiler output")

    def unexpected_wrapper(*args):
        pytest.fail("Compile-only diagnostic must not construct a launch wrapper.")

    monkeypatch.setattr(native.ctypes, "CDLL", unexpected_cdll)

    with pytest.raises(PROBE._CompiledOnly):
        native.materialize_native_library(
            compilation, source_suffix="ascendc", compile_library=fake_compile,
            wrapper=unexpected_wrapper,
        )

    assert Path(report["compiled_library"]).is_file()
    assert report["native_bindings_skipped"] == 1
    assert milestones == ["native_binding_skipped"]


def test_requested_native_stack_requires_available_api(monkeypatch):
    calls = []
    monkeypatch.setattr(PROBE.faulthandler, "disable", lambda: calls.append("disable"))
    report = {}

    with pytest.raises(RuntimeError, match="unavailable"):
        PROBE.install_native_stack(SimpleNamespace(_C=SimpleNamespace()), report, requested=True)

    assert not calls
    assert report["native_stack"] == {
        "requested": True, "available": False, "enabled": False,
        "python_faulthandler_disabled": False}


def test_native_stack_disables_python_handler_before_install(monkeypatch):
    calls = []
    monkeypatch.setattr(PROBE.faulthandler, "disable", lambda: calls.append("disable"))
    torch = SimpleNamespace(_C=SimpleNamespace(
        _set_print_stack_traces_on_fatal_signal=lambda flag: calls.append(("native", flag))))
    report = {}
    PROBE.install_native_stack(torch, report, requested=True)
    assert calls == ["disable", ("native", True)]
    assert report["native_stack"]["enabled"] is True
    assert report["native_stack"]["python_faulthandler_disabled"] is True


def test_native_stack_survives_python_finalization_for_dso_abort(tmp_path):
    import torch

    compiler = shutil.which("cc")

    if compiler is None or not callable(getattr(torch._C, "_set_print_stack_traces_on_fatal_signal", None)):
        pytest.skip("The destructor probe requires a C compiler and Torch's native API.")

    source = tmp_path / "abort_at_exit.c"
    library = tmp_path / "abort_at_exit.so"
    source.write_text(
        '#include <stdio.h>\n#include <stdlib.h>\n'
        'extern int Py_IsInitialized(void);\n'
        '__attribute__((destructor)) static void abort_at_exit(void) {\n'
        '    fprintf(stderr, "PROBE_DTOR_PYTHON_INITIALIZED=%d\\n", Py_IsInitialized());\n'
        '    fflush(stderr);\n    abort();\n}\n'
    )
    subprocess.run([compiler, "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    program = (
        "import ctypes,importlib.util,json,resource,sys; from pathlib import Path; import torch; "
        "resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
        f"spec=importlib.util.spec_from_file_location('probe',{str(SCRIPT)!r}); "
        "probe=importlib.util.module_from_spec(spec); spec.loader.exec_module(probe); "
        "report={}; "
        "probe.install_native_stack(torch,report,requested=True); "
        f"library=ctypes.CDLL({str(library)!r}); "
        "report['body_ok']=True; Path(sys.argv[1]).write_text(json.dumps(report))"
    )
    result = _run(tmp_path, program, timeout=20)
    assert result["body_ok"] is True
    assert result["passed"] is False
    assert result["returncode"] == -signal.SIGABRT
    log = (tmp_path / "worker.log").read_text()
    assert "PROBE_DTOR_PYTHON_INITIALIZED=0" in log
    assert "SIGABRT" in log
    assert "FatalSignalHandler" in log

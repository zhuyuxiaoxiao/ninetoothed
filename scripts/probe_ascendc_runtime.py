"""Diagnose AscendC import, native loading, launch, and whole-process exit.

Each stage runs in a fresh child. A completed worker body is not a successful
probe unless that child also exits normally. Empty kernels do not validate add
arithmetic, guard instructions that may be optimized away, or performance.
"""

import argparse
import faulthandler
import importlib
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path


DEFAULT_STAGES = ("torch", "import", "load", "launch")
STAGES = DEFAULT_STAGES + ("compile",)
TASK = "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
CUBE = "#ifdef __DAV_C220_CUBE__\n    return;\n#endif\n"
GUARD = "    if (GetBlockIdx()!=0 || GetSubBlockIdx()!=0) { return; }\n"


class _CompiledOnly(Exception):
    """Stop after producing a library and before loading it."""


def compile_only_binder(report, milestone):
    """Create a diagnostic barrier at the native loading boundary."""
    def stop_before_load(path, entrypoint, *, snapshot=False):
        library = Path(path).resolve()

        if not library.is_file():
            raise RuntimeError("Compile-only barrier reached without a library.")

        report["compiled_library"] = str(library)
        report["entrypoint"] = entrypoint
        report["native_bindings_skipped"] += 1
        milestone("native_binding_skipped")

        raise _CompiledOnly

    return stop_before_load


def install_native_stack(torch, report, *, requested):
    """Keep Torch's native fatal-signal handler installed through Python exit."""
    setter = getattr(getattr(torch, "_C", None), "_set_print_stack_traces_on_fatal_signal", None)
    state = {"requested": requested, "available": callable(setter), "enabled": False,
             "python_faulthandler_disabled": False}
    report["native_stack"] = state

    if not requested:
        return

    if not callable(setter):
        raise RuntimeError("Torch native fatal-signal stack API is unavailable.")

    faulthandler.disable()
    state["python_faulthandler_disabled"] = True
    setter(True)
    state["enabled"] = True


def empty_source(source):
    """Replace one device body while retaining its signature and host wrapper."""
    kernels = list(re.finditer(
        r'extern "C" __global__ __aicore__ void (\w+)_kernel\(', source
    ))

    if len(kernels) != 1:
        raise ValueError("Expected exactly one generated AscendC kernel.")

    name = kernels[0].group(1)
    hosts = list(re.finditer(
        r'\nextern "C" int launch_' + re.escape(name) + r'\(', source
    ))

    if len(hosts) != 1:
        raise ValueError("Expected one matching host launcher.")

    start = source.find(") {", kernels[0].end(), hosts[0].start())
    end = source.rfind("\n}", start, hosts[0].start())

    if start < 0 or end < start or source[end:hosts[0].start()].strip() != "}":
        raise ValueError("Could not identify the complete device body.")

    start += len(") {")
    body = source[start:end]

    if TASK.strip() not in body or CUBE not in body or GUARD.strip() not in body:
        raise ValueError("Unexpected generated task/guard contract.")
    return source[:start] + "\n" + TASK + CUBE + GUARD + source[end:]


def write_json(path, value):
    """Publish a complete progress report atomically."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def git_state(root):
    """Record actual source revisions without refreshing Git's index."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], env=env, text=True, timeout=10
        ).rstrip("\n")

    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError(f"Expected a repository root: {root}.")
    return {"root": str(root), "commit": git("rev-parse", "HEAD"),
            "status": git("status", "--porcelain", "--untracked-files=normal")}


def terminate_group(process):
    """Stop this worker's session, including descendants that ignore SIGTERM."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

        process.wait()


def run_child(command, *, report_path, log_path, cwd, timeout, loader_debug=False):
    """Judge a worker using its actual exit, including late crashes."""
    started = time.monotonic()
    timed_out = False
    child_env = dict(os.environ, PYTHONNOUSERSITE="1")

    if loader_debug:
        child_env.update(LD_DEBUG="libs,files", LD_DEBUG_OUTPUT=str(cwd / "loader"))

    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, env=child_env,
        )

        try:
            deadline = started + timeout

            while True:
                remaining = deadline - time.monotonic()

                try:
                    process.wait(timeout=max(0, min(10, remaining)))
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise

                    try:
                        current = json.loads(report_path.read_text()).get("milestone")
                    except (OSError, ValueError):
                        current = "waiting for worker report"

                    print(f"WAIT {cwd.name}: {current}", flush=True)
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate_group(process)
        except KeyboardInterrupt:
            terminate_group(process)
            raise

    try:
        worker = json.loads(report_path.read_text())
    except (OSError, ValueError):
        worker = {}

    returncode = process.returncode
    body_ok = worker.get("body_ok") is True
    signal_name = None

    if returncode < 0:
        try:
            signal_name = signal.Signals(-returncode).name
        except ValueError:
            signal_name = f"SIGNAL_{-returncode}"

    loader_path = cwd / f"loader.{process.pid}"

    return {
        "passed": returncode == 0 and body_ok and not timed_out,
        "body_ok": body_ok,
        "pid": process.pid,
        "returncode": returncode,
        "signal": signal_name,
        "timed_out": timed_out,
        "elapsed_seconds": time.monotonic() - started,
        "log": str(log_path),
        "worker_report": str(report_path),
        "last_milestone": worker.get("milestone"),
        "native_stack": worker.get("native_stack"),
        "loader_debug": loader_debug,
        "loader_log": str(loader_path) if loader_debug and loader_path.is_file() else None,
    }


def worker(stage, output, compiler, ntops, *, native_stack=False):
    """Exercise one stage and permit normal interpreter teardown."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    faulthandler.enable(all_threads=True)
    report_path = output / "worker.json"
    report = {"stage": stage, "body_ok": False, "python": sys.executable,
              "python_version": sys.version, "scope": "empty-kernel diagnostic",
              "add_correctness_validated": False, "performance_measured": False,
              "native_stack": {"requested": native_stack, "available": None,
                               "enabled": False, "python_faulthandler_disabled": False}}

    def milestone(name):
        report["milestone"] = name
        write_json(report_path, report)
        print(f"[{stage}] {name}", flush=True)

    def checked_module(name, root):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()

        if not path.is_relative_to(root / "src"):
            raise RuntimeError(f"Unexpected module source for {name}: {path}.")

        report.setdefault("module_files", {})[name] = str(path)

        return module

    def save_maps():
        maps = Path("/proc/self/maps")

        if maps.is_file():
            (output / "maps.txt").write_text(maps.read_text())
            report["maps"] = str(output / "maps.txt")

    try:
        milestone("source_and_environment")
        report["repositories"] = {
            "compiler": git_state(compiler), "operators": git_state(ntops)}
        sys.path[:0] = [str(compiler / "src"), str(ntops / "src")]
        cache = output / "cache"
        cache.mkdir()
        os.environ.update(
            NINETOOTHED_BACKEND="ascendc", NINETOOTHED_PLATFORM="generic",
            NINETOOTHED_ASCENDC_ARCH="ascend910b2",
            NINETOOTHED_CACHE_DIR=str(cache), PYTHONNOUSERSITE="1",
        )
        os.environ.pop("NINETOOTHED_COMPUTE_ARCH", None)
        milestone("torch_import")
        import torch
        import torch_npu

        report["packages"] = {
            name: {"version": module.__version__, "file": module.__file__}
            for name, module in (("torch", torch), ("torch_npu", torch_npu))}

        if not torch.npu.is_available():
            raise RuntimeError("NPU is unavailable.")

        torch.npu.set_device(0)
        report["device"] = torch.npu.get_device_name(0)
        milestone("torch_reference")
        host_x = torch.arange(17, dtype=torch.float32) / 16
        host_y = torch.full((17,), 0.25, dtype=torch.float32)
        x, y = host_x.to("npu:0"), host_y.to("npu:0")
        reference = x + y
        torch.npu.synchronize()
        torch.testing.assert_close(reference.cpu(), host_x + host_y, rtol=0, atol=0)
        report["torch_reference_passed"] = True
        install_native_stack(torch, report, requested=native_stack)

        if native_stack:
            milestone("native_fatal_signal_handler_enabled")

        if stage != "torch":
            milestone("compiler_import")
            checked_module("ninetoothed", compiler)

        if stage in {"compile", "load", "launch"}:
            checked_module("ntops_lab", ntops)
            emitter = checked_module("ninetoothed.backends.emitters.ascendc", compiler)
            native = checked_module("ninetoothed.backends.materializers.ascendc", compiler)
            common = checked_module("ninetoothed.backends.materializers.native", compiler)
            render_original = emitter.AscendCTarget.render_module
            wrapper_original = native._ascendc_wrapper
            binder_original = common._bind_native_function
            report.update(source_hooks=0, wrapper_hooks=0, suppressed_launches=0,
                          native_bindings_skipped=0)

            def render_empty(target, context):
                source = empty_source(render_original(target, context))
                report["source_hooks"] += 1
                path = output / f"source-{report['source_hooks']:02d}.ascendc"
                path.write_text(source)
                milestone("empty_source_generated")

                return source

            def diagnostic_wrapper(function, abi, specs):
                real_wrapper = wrapper_original(function, abi, specs)
                report["wrapper_hooks"] += 1
                report["libraries_after_load"] = [
                    str(path) for path in cache.rglob("*.so")
                ]

                if not report["libraries_after_load"]:
                    raise RuntimeError("Native wrapper reached without a compiled library.")

                save_maps()
                milestone("native_library_bound")

                if stage == "launch":
                    return real_wrapper

                def suppressed(*args, **kwargs):
                    # Retain the real wrapper while suppressing only invocation.
                    _ = real_wrapper
                    report["suppressed_launches"] += 1
                    milestone("native_launch_suppressed")

                return suppressed

            sentinel = torch.full((17,), -123.25, dtype=torch.float32)
            out = sentinel.to("npu:0")
            torch.npu.synchronize()
            emitter.AscendCTarget.render_module = render_empty
            native._ascendc_wrapper = diagnostic_wrapper

            if stage == "compile":
                common._bind_native_function = compile_only_binder(report, milestone)

            try:
                compiled_only = False

                try:
                    milestone("operator_import")
                    operator = checked_module("ntops_lab.kernels.pointwise.add", ntops)
                    milestone("compile_only" if stage == "compile" else
                              "compile_load" if stage == "load" else "compile_load_launch")
                    operator.kernel(x, y, out)
                except _CompiledOnly:
                    if stage != "compile":
                        raise

                    compiled_only = True

                if not report["source_hooks"]:
                    raise RuntimeError("Empty-source hook did not execute.")

                if stage == "compile":
                    if not compiled_only or not report["native_bindings_skipped"]:
                        raise RuntimeError("Compile-only binding barrier did not execute.")

                    if report["wrapper_hooks"] or report["suppressed_launches"]:
                        raise RuntimeError("Compile-only probe unexpectedly reached a wrapper.")

                    if not Path(report["compiled_library"]).is_file():
                        raise RuntimeError("Compiled library is missing after the barrier.")
                else:
                    library = getattr(operator.kernel, "_library", None)

                    if not library or not Path(library).is_file():
                        raise RuntimeError("No loaded native-library path recorded.")

                    report["library"] = str(Path(library).resolve())
                    report["generated_source"] = getattr(operator.kernel, "_source", None)

                    if not report["wrapper_hooks"]:
                        raise RuntimeError("Native wrapper hook did not execute.")

                    if stage == "load" and not report["suppressed_launches"]:
                        raise RuntimeError("Load-only invocation was not suppressed.")

                milestone("synchronize_and_sentinel")
                torch.npu.synchronize()
                torch.testing.assert_close(out.cpu(), sentinel, rtol=0, atol=0)
                save_maps()
            finally:
                emitter.AscendCTarget.render_module = render_original
                native._ascendc_wrapper = wrapper_original
                common._bind_native_function = binder_original

        report["body_ok"] = True
        milestone("body_complete_waiting_for_normal_exit")

        return 0
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
        milestone("body_failed")

        return 1


def main(argv=None):
    """Run isolated diagnostic stages and publish their whole-process results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ntops-repo", type=Path, required=True)
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument(
        "--loader-debug", action="store_true",
        help="Write child dynamic-loader activity to per-stage loader.PID logs.",
    )
    parser.add_argument(
        "--native-stack", action="store_true",
        help="Install Torch's native fatal-signal handler for interpreter teardown.",
    )
    parser.add_argument("--worker", choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    stages = args.stages.split(",")

    if not stages or len(set(stages)) != len(stages) or any(s not in STAGES for s in stages):
        parser.error("--stages requires distinct names from torch,import,compile,load,launch")

    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    output = args.output_dir.resolve()
    compiler = Path(__file__).resolve().parents[1]
    ntops = args.ntops_repo.resolve()

    if args.worker:
        return worker(args.worker, output, compiler, ntops, native_stack=args.native_stack)

    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"

    if summary_path.exists():
        parser.error("Output already contains summary.json; use a fresh directory")

    summary = {"scope": "AscendC empty-kernel/process-exit diagnostic",
               "add_correctness_validated": False, "performance_measured": False,
               "planned_stages": stages, "loader_debug": args.loader_debug,
               "native_stack": args.native_stack, "stages": {}, "passed": False}
    write_json(summary_path, summary)

    for stage in stages:
        stage_dir = output / stage
        stage_dir.mkdir()
        print(f"START {stage}; log: {stage_dir / 'worker.log'}", flush=True)
        command = [sys.executable, "-u", "-X", "faulthandler", str(Path(__file__).resolve()),
                   "--worker", stage, "--output-dir", str(stage_dir),
                   "--ntops-repo", str(ntops)]

        if args.native_stack:
            command.append("--native-stack")

        result = run_child(
            command, report_path=stage_dir / "worker.json", log_path=stage_dir / "worker.log",
            cwd=stage_dir, timeout=args.timeout, loader_debug=args.loader_debug,
        )
        summary["stages"][stage] = result
        write_json(summary_path, summary)
        print(f"END {stage}: passed={result['passed']} returncode={result['returncode']} "
              f"signal={result['signal']} timed_out={result['timed_out']}", flush=True)

        if result["loader_log"]:
            print(f"Loader log: {result['loader_log']}", flush=True)

        if not result["passed"]:
            print(f"Stopped; inspect {summary_path}", flush=True)

            return 1

    summary["passed"] = True
    write_json(summary_path, summary)
    print(f"All requested stages exited normally; report: {summary_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

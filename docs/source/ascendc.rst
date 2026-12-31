AscendC backend
===============

The AscendC backend compiles typed SSA with the local CANN CCEC compiler and
launches the resulting library on the current ``torch_npu`` stream. Install a
matching CANN and ``torch_npu`` environment and source the toolkit's
``set_env.sh`` before using the backend. Compiler discovery uses
``NINETOOTHED_ASCENDC_COMPILER``, ``PATH`` and the installed toolkit paths.

Select ``backend="ascendc"`` in ``ninetoothed.make``. For the Ascend910B2C,
``platform="ascend-910b2c"`` records the concrete device contract. Execution
uses NPU devices even with the legacy ``generic`` platform description.
The only backend option is ``arch``: ``native`` by default, or ``dav-c220``
and supported Ascend 910B family names. ``NINETOOTHED_ASCENDC_ARCH`` can supply
a concrete architecture for native selection. The resolved architecture and
local compiler identity participate in the compilation cache key.

The baseline uses the shared SSA walker for indexed and masked memory access,
broadcasting, loops, reductions and decomposed linear algebra. A single scalar
executor visits the logical task domain, including tails and in-place writes.
GM access uses byte-counted DMA through a reserved UB scratch slot, avoiding
scalar DCache writeback conflicts between disjoint views on different streams.
Transfers complete before the slot is reused; eligible tile arenas cannot
overlap this scratch region.
Eligible loop and reduction programs reuse the shared bounded tile planner.
Its local storage is allocated from one UB arena, with typed lifetimes and
simultaneous region yields. Pure elementwise values may be recomputed at their
consumers to fit the resource budget. A nonoverlap guard protects the tile
path; programs outside its legality conditions retain scalar access.

FP16 and BF16 operations preserve their declared result boundaries. Scalar
reductions accumulate these types in FP32 and convert the result back to its
declared type. Integer data and indices use native integer arithmetic.
FP16 host scalar arguments use an explicit 16-bit storage ABI. Built artifacts
support AOT construction and ``ninetoothed.compiler.load_built_artifact``
reload, including validation of this scalar ABI.

Atomic updates are rejected: serial execution within a kernel does not provide
atomicity with other streams. Float64 and float8 device arithmetic are also
unsupported. This baseline has no vector instruction selection, overlapped
DMA schedule, Cube matrix primitives or autotuning. Large fused kernels can
therefore be slow; target performance optimizations belong to subsequent
changes.

Investigating native process failures
------------------------------------

For the CANN 8.1 compatibility investigation, use the runtime probe from the
compiler checkout being tested. Activate the matching Python environment and
source CANN's environment first, then run:

.. code-block:: console

   python scripts/probe_ascendc_runtime.py \
       --ntops-repo /path/to/ntops.lab \
       --output-dir /persistent/results/runtime-probe

The parent process runs four fresh child processes in order:

* ``torch`` performs a PyTorch reference calculation and synchronization.
* ``import`` also imports NineToothed from the selected compiler checkout.
* ``load`` compiles and loads an empty native kernel library without launching it.
* ``launch`` launches that empty kernel and checks synchronization and an
  unchanged output sentinel.

Each child has its own compilation cache, log and report. The parent considers a
stage successful only when its body checks complete **and** the process exits
with status zero. A crash during interpreter or library shutdown remains a
failure even if the child's checks finished. Execution stops at the first failed
stage; ``--stages load`` can select a single stage for a later comparison.

The reports record source revisions, actual module paths, generated sources and
libraries. On Linux, loaded-library mappings are saved before normal exit to
help investigate runtime or library cleanup. The probe does not change the
production emitter or launcher, validate add arithmetic, or measure performance.
An empty kernel can have its guards optimized away, so a successful launch does
not establish that nonempty kernels or their memory accesses are correct.

First investigate the earliest failing stage. Import failures concern Python
loading; load-only failures narrow the investigation to compilation, library
loading or shutdown; failures appearing only after launch require a comparison
of native launch and cleanup. Keep the original failing add result separately.

When a container does not permit debugger tracing, collect the dynamic loader's
initialization and cleanup log for the load-only stage:

.. code-block:: console

   python scripts/probe_ascendc_runtime.py \
       --ntops-repo /path/to/ntops.lab \
       --output-dir /persistent/results/loader-probe \
       --stages load --loader-debug

This Linux/glibc diagnostic sets ``LD_DEBUG=libs,files`` for the worker and its
subprocesses. Each stage result records the worker ``pid`` and its ``loader_log``
path, so compiler and Git subprocess logs can be distinguished from the Python
worker's log. The parent retains its normal timeout and exit-status checks.
The final ``calling fini`` record identifies a cleanup entry being entered;
it does not by itself establish the failing function or root cause.

To separate compilation from loading, include the opt-in ``compile`` stage.
It completes source generation and compilation, then stops immediately before
binding the generated library. Unlike ``load``, it does not load that generated
kernel library or construct its launch wrapper. The default four stages remain
unchanged.

For a heap error or fatal signal during process exit, an instrumented comparison
can request Torch's native fatal-signal stack handler:

.. code-block:: console

   python scripts/probe_ascendc_runtime.py \
       --ntops-repo /path/to/ntops.lab \
       --output-dir /persistent/results/native-stack-probe \
       --stages torch,import,compile,load --native-stack

The worker verifies that the installed Torch build provides the native handler.
After the reference calculation and before compiler import or native loading,
this optional mode disables Python's faulthandler and installs Torch's native
handler once. Disabling the Python handler prevents interpreter finalization
from restoring its previous signal handlers over the native handler. This mode
does not require debugger tracing, and fatal signals still count as failures.

Inspect the earliest failed stage and its ``worker.log``. Native stack output is
best effort: heap damage, subsequent signal-handler changes or library teardown
can prevent a complete trace. The parent's timeout and exit-status checks remain
the result criteria. These diagnostics do not bypass NPU shutdown or change
the production backend's library ownership.

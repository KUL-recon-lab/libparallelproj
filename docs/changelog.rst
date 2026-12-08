Changelog
=========

v3.1.0 (2026-12-08)
-------------------

The library is unchanged compared to 3.0.0: same C API and ABI
(``libparallelproj.so.3``), same results. conda-forge builds are built exactly as before
(drop-in update). New are PyPI wheels of the Python bindings and running the gallery examples
on Google Colab.

Added
^^^^^

* **PyPI wheels of the Python bindings** (``parallelproj_core``), as an alternative to
  conda-forge for pip / uv environments (e.g. Google Colab):

  .. code-block:: bash

     pip install parallelproj-core          # CPU (OpenMP)
     pip install parallelproj-core-cuda12   # NVIDIA GPUs, CUDA 12 driver
     pip install parallelproj-core-cuda13   # NVIDIA GPUs, CUDA 13 driver (>= 580)

  - ``parallelproj-core``: Linux x86_64 / aarch64, macOS arm64 (>= 11), Windows AMD64, and
    an sdist;
  - ``parallelproj-core-cuda12`` / ``-cuda13``: Linux x86_64, with the CUDA runtime linked
    statically, so only the NVIDIA driver is needed. Kernels for sm_70 (CUDA 12) / sm_75
    (CUDA 13) up to sm_120 (Volta / Turing to Blackwell), plus PTX for newer GPUs;
  - all three install the same module ``parallelproj_core`` (install only one of them); one
    ``cp312-abi3`` wheel per platform for all Python versions >= 3.12;
  - the wheels contain only the Python module and are meant for environments without conda,
    above all Google Colab. **conda-forge remains the recommended installation**: it selects the
    right CUDA build automatically and also provides the C/C++ library, headers and CMake
    package (see the installation guide).

  The wheels are built with scikit-build-core (``pyproject.toml``), and the C API is
  linked statically into the module. They are built and tested by cibuildwheel
  (``.github/workflows/build_wheels.yml``) and uploaded to PyPI for every release tag
  (trusted publishing). The CUDA wheels bundle the CUDA runtime under the NVIDIA CUDA EULA;
  ``THIRD_PARTY_NOTICES`` lists it together with nanobind and tsl::robin_map, which are
  compiled into all wheels.
  (`#78 <https://github.com/KUL-recon-lab/libparallelproj/issues/78>`_, `#79 <https://github.com/KUL-recon-lab/libparallelproj/pull/79>`_, `#80 <https://github.com/KUL-recon-lab/libparallelproj/pull/80>`_,
  `#81 <https://github.com/KUL-recon-lab/libparallelproj/pull/81>`_, `#83 <https://github.com/KUL-recon-lab/libparallelproj/pull/83>`_)

* **"Open in Colab"** badge on every gallery example: the example opens as a notebook in
  Google Colab. Its first cell installs ``parallelproj-core-cuda12`` (GPU runtime) or
  ``parallelproj-core`` from PyPI, in the version of the documentation, and downloads the
  helper modules of the examples. The downloadable notebooks start with the same cell.
  (`#82 <https://github.com/KUL-recon-lab/libparallelproj/pull/82>`_)

* CMake option ``PARALLELPROJ_STATIC_CUDART`` (default ``OFF``): link the static CUDA
  runtime instead of ``libcudart.so`` (used for the CUDA wheels).

Changed
^^^^^^^

* Gallery examples: ``array_backend()`` uses PyTorch on the GPU if CuPy is not installed
  (e.g. on Colab), and ``PARALLELPROJ_EXAMPLES_BACKEND`` (``numpy``, ``cupy``, ``torch``)
  selects the backend explicitly.

v3.0.0 (2026-11-24)
-------------------

3.0 bundles the changes planned for 2.1 (never released) with CUDA stream
support, which changes the C API signatures (ABI). Code that includes
``parallelproj.h`` compiles unchanged, but has to be rebuilt.

Upgrading from 2.x
^^^^^^^^^^^^^^^^^^

**C / C++ code**

* **Rebuild** everything that links ``libparallelproj``: the shared library is now
  ``libparallelproj.so.3`` (ABI change). Source code compiles unchanged: the new
  trailing ``void *stream = nullptr`` parameter of all projector functions has a
  default value, so existing calls keep their synchronous behavior.
* Code that **declares the projector functions itself or stores typed function
  pointers** to them has to add the ``stream`` parameter.
* The compile-time macro ``MAX_NUM_TOF_WEIGHTS`` is gone (the TOF window is fixed to
  at most 64 TOF bins, ``PARALLELPROJ_TOF_MAX_WINDOW_BINS``).
* **CMake:** ``find_package(parallelproj 2.0 ...)`` still finds 3.x (version
  compatibility ``AnyNewerVersion``, because the source API is unchanged). Building
  libparallelproj itself now needs a C++17 compiler (the public header only needs
  C++11) and CMake >= 3.31.

**Python code** (``parallelproj_core``)

* Works unchanged. ``stream`` is an optional keyword argument.
* ``device_id`` defaults to -1 (automatic): GPU arrays are projected on their own GPU,
  and an explicit ``device_id`` that does not match the GPU of the arrays raises a
  ``ValueError`` (see "Changed").

**Results**

* Projections change slightly (see "Breaking changes"): the TOF kernel is truncated
  and renormalized in all TOF projectors (up to ~0.3 % of the maximum of a TOF
  projection), and several bug fixes change TOF listmode projections, non-zero TOF
  center offsets and the TOF sinogram back projection of signed data (see "Fixed").
  Regression tests that compare with 2.x results need new reference values.

**Worth adopting**

* **Sort TOF listmode events** once with ``tof_lm_sort_key`` (e.g. per subset): up to
  ~9x faster TOF listmode projections on GPUs.
* **CUDA streams** (``stream=``) for asynchronous calls and several GPUs in parallel,
  and the GIL is released during projections.
* **Tabulated TOF kernels** (``*_tab``) and the fast TOF listmode **point projector**.

**conda-forge**

* Packages built against libparallelproj 2.x (e.g. STIR) keep requiring 2.0.x
  (``run_exports``) until they are rebuilt against 3.x, so they cannot be installed
  in the same environment as libparallelproj 3.x before that. Their source code
  compiles unchanged against 3.x.

Breaking changes
^^^^^^^^^^^^^^^^

* **C API: new trailing parameter ``void *stream = nullptr`` of all projector
  functions** (see "Added"). Existing calls compile unchanged and keep their
  synchronous behavior, but the ABI changed: the shared library version (SONAME)
  is now ``libparallelproj.so.3``, and binaries built against 2.x must be rebuilt.
  Code that stores typed function pointers to the projector functions, or
  declares them itself, needs to add the parameter.
  (`#41 <https://github.com/KUL-recon-lab/libparallelproj/issues/41>`_)
* **Changed numerical results** (bug fixes, see "Fixed"): non-zero TOF center
  offsets for LORs with ``lor_end[dir] < lor_start[dir]``; TOF listmode
  projections (~0.1 % for typical TOF kernels, more for kernels that are narrow
  compared to the TOF bin width); TOF sinogram back projection of signed data.
* **Changed numerical results: truncated TOF kernel in all TOF projectors** (see
  "Changed"). Differences to 2.x are up to ~0.3 % of the maximum of a TOF
  projection, at the edges of the TOF window; TOF listmode projections of kernels
  that are narrow compared to the voxels change more (they now equal the TOF
  sinogram bins).
  (`#43 <https://github.com/KUL-recon-lab/libparallelproj/issues/43>`_)
* **Removed the compile-time macro ``MAX_NUM_TOF_WEIGHTS``** (``utils.h``). The
  maximum TOF window of 64 bins is now fixed.
  (`#43 <https://github.com/KUL-recon-lab/libparallelproj/issues/43>`_)
* **Python bindings:** ``device_id`` defaults to -1 (automatic) and must match
  the GPU of GPU input arrays if given (see "Changed").

Added
^^^^^

* **TOF projectors with a tabulated (non-Gaussian, possibly asymmetric) TOF kernel:**
  ``joseph3d_tof_sino_fwd_tab``, ``joseph3d_tof_sino_back_tab``,
  ``joseph3d_tof_lm_fwd_tab`` and ``joseph3d_tof_lm_back_tab`` (C API and Python). The
  kernel is given as a table of its cumulative distribution F(u) on a uniform grid from
  ``u_min`` to ``u_max`` in spatial units (u positive towards the LOR end point; from a
  measured arrival time difference dt = t(start) - t(end): u = c dt / 2), and can be
  stretched per LOR / event with ``tof_kernel_scale``. The TOF bin width is not part of
  the table (the projectors integrate the kernel over each TOF bin). Speed: on CPUs
  ~1.6x faster than the Gaussian kernel (table lookup instead of erf), on GPUs about the
  same. See the theory section and the new gallery example.
  (`#46 <https://github.com/KUL-recon-lab/libparallelproj/issues/46>`_)

* **Much faster TOF listmode projections with sorted events:** new function
  ``tof_lm_sort_key`` (C API and Python, CPU and CUDA). It computes a 64-bit sort key per
  event: the principal axis of its LOR and the 3D Morton (Z-order) code of the grid cell
  (2 x 2 x 2 voxels) that contains its TOF center. Sorting the events by this key once
  (e.g. per subset, reused in all iterations) brings events with nearby TOF centers
  together, so that consecutive GPU threads access the same image region. Measured on an
  RTX A4500 (10 M events, SIGNA-like geometry): TOF listmode forward projection 8.5x and
  back projection 8.8x faster than with time-ordered (random) events; on a 4-core CPU the
  back projection was ~1.5x faster. The order does not change the projections. New
  documentation section "Listmode: the order of the events matters" (performance page),
  gallery example "Faster TOF Listmode Projections by Sorting the Events" and
  ``scripts/benchmark_tof_listmode.py``.
  (`#54 <https://github.com/KUL-recon-lab/libparallelproj/issues/54>`_)

* **TOF listmode projectors visit fewer image planes:** the planes of an event are now
  selected with a margin of half a TOF bin (plus 0.001) around the kernel support instead
  of one TOF bin; the extra planes always had weight 0. ~12 % fewer planes for TOF bins of
  ~sigma (3 sigma), ~3 % for TOF bins of sigma / 5; results are unchanged.
  (`#54 <https://github.com/KUL-recon-lab/libparallelproj/issues/54>`_)

* **TOF window limit of 64 bins only applies with more than 64 TOF bins; Python
  warning.** The TOF window of an image plane now contains only existing TOF bins, so it
  has at most ``min(floor(support) + 2, num_tof_bins)`` bins: with at most 64 TOF bins,
  all TOF projections are exact, however wide the kernel (previously, kernels wider than
  ~62 TOF bins were always truncated). The accumulator size of the TOF sinogram
  projectors is chosen from the same bound (smaller for few TOF bins). If a call needs
  windows of more than 64 bins, the Python functions issue a ``UserWarning`` (checked if
  sigma / the kernel scale are CPU arrays). New: ``PARALLELPROJ_TOF_MAX_WINDOW_BINS``
  (C) and ``parallelproj_core.tof_max_window_bins`` (Python).
  (`#46 <https://github.com/KUL-recon-lab/libparallelproj/issues/46>`_)

* **CUDA stream support.** All projector functions take an optional CUDA stream
  (C API: ``void *stream = nullptr``; Python: ``stream=None``, an integer handle
  such as ``torch.cuda.current_stream(dev).cuda_stream`` or
  ``cupy.cuda.get_current_stream().ptr``, where ``0`` is the default stream).

  - Without a stream, a call is synchronous as before: results are complete on
    return.
  - With a stream, all copies and the kernel are queued on that stream and, for
    GPU arrays, the call returns immediately, like a PyTorch / CuPy operation on
    that stream. This allows inputs produced on side streams, several GPUs
    running concurrently from one Python thread, and recording projector calls
    in CUDA graphs.
  - Calls with CPU arrays always return complete results.
  - CUDA graph capture works with PyTorch tensors directly. CuPy arrays have to
    be passed as ``x.__dlpack__(stream=handle)`` during capture: the bindings
    import arrays via DLPack without a stream, and CuPy then orders the legacy
    default stream after its current stream, which is not allowed during capture.
  - Temporary device buffers are allocated, copied and freed stream-ordered
    (``cudaMallocAsync`` / ``cudaFreeAsync``), and the image dimensions are
    passed to the kernels by value, so asynchronous calls do not synchronize
    internally.

  (`#41 <https://github.com/KUL-recon-lab/libparallelproj/issues/41>`_)

* **New gallery examples for multiple GPUs** (PyTorch):

  - "Multiple GPUs and CUDA Streams": synchronous vs. asynchronous calls, a mini
    batch split across several GPUs, an autograd layer that works with one or
    several GPUs, and how to time GPU code (non-TOF and TOF sinogram projectors),
  - "Multiple GPUs: TOF Listmode Projections": TOF listmode projectors with a different
    number of events per sample, load balancing across GPUs, and a training step
    with the Poisson listmode log-likelihood.

  Shared helpers are in ``docs/examples/gpu_utils.py``. Examples with ``gpu`` in
  their file name are not executed when the docs are built.

* **Python bindings release the GIL** while a projector runs, so that other
  Python threads (e.g. one thread per GPU) can run in the meantime.
  (`#41 <https://github.com/KUL-recon-lab/libparallelproj/issues/41>`_)

* **TOF listmode "point" projector:** new ``tof_lm_point_fwd`` /
  ``tof_lm_point_back`` (C API and Python bindings, CPU/OpenMP and CUDA).
  Every event is reduced to a single point, the center of its TOF bin (same
  bin placement and center-offset convention as the TOF listmode Joseph
  projectors). The forward projector trilinearly interpolates the image at
  that point, the back projector is its exact adjoint (trilinear splatting
  with atomic adds). Back projecting events with value 1 gives a TOF
  "histo-image". No ray tracing and no TOF kernel are involved, which makes
  this pair much faster than ``joseph3d_tof_lm_*`` -- intended for quick
  looks, motion detection on short frames, inputs for neural networks, and as
  an approximate TOF projector in iterative methods.

* **Benchmark and profiling scripts** in ``scripts/`` (overview in
  ``scripts/README.md``): scaling of the TOF listmode projectors with the number of
  events (random vs. sorted), a mini-batch benchmark (B data sets sharing one projector,
  Poisson gradient + Hessian layer), a comparison of speed and results of two library
  versions (e.g. 2.x vs. 3.0), a driver for Nsight Compute profiling of the non-TOF
  sinogram projectors, and presets for one OSEM subset of the full SIGNA sinogram in
  ``benchmark_tof_sinogram.py``.
  (`#63 <https://github.com/KUL-recon-lab/libparallelproj/issues/63>`_)

* **pixi environment ``docs-gpu``** (docs + CUDA 13) to build the
  documentation on a GPU system with a CUDA build of ``parallelproj_core``
  (``pixi run docs-gpu``, CMake preset ``docs-cuda13``), executing all gallery
  examples including the multi-GPU ones, and ``scripts/run_examples.py``
  (``pixi run run-examples-gpu`` / ``pixi run -e docs run-examples``) to run
  every example as a standalone script.
  (`#59 <https://github.com/KUL-recon-lab/libparallelproj/issues/59>`_)

* **Test of all CUDA projectors with host, CUDA device and CUDA managed arrays**
  (``tests/test_memory_types.py``, needs a GPU and CuPy): every projector, including the
  tabulated-kernel and point projectors and ``tof_lm_sort_key``, synchronously and on a
  side stream, compared with the results for host arrays; mixing device and managed main
  arrays is rejected. Before, managed arrays were only tested for the non-TOF projectors.
  (`#75 <https://github.com/KUL-recon-lab/libparallelproj/issues/75>`_)

Changed
^^^^^^^

* **C++17 is set explicitly** for all C++ and CUDA sources (``CMAKE_CXX_STANDARD`` /
  ``CMAKE_CUDA_STANDARD`` 17); before, the compiler default was used (C++14 for MSVC). The
  public header ``parallelproj.h`` still only needs C++11.

* **Non-TOF forward projection accumulates in a register** and writes every projection
  value once, instead of reading and writing it in every image plane (the output and the
  image may alias, so the compiler could not keep the sum in a register). Results are
  unchanged.
  (`#67 <https://github.com/KUL-recon-lab/libparallelproj/issues/67>`_)

* **Much faster TOF sinogram forward projection, especially on GPUs.** The TOF
  sums of a LOR are kept in a sliding window in registers and every TOF bin is
  written exactly once, instead of adding into all bins of the TOF window in
  global memory for every image plane. The accumulator size (8 to 64 TOF bins) is
  chosen per LOR on the device (no host synchronization, LOR-dependent TOF
  resolution supported); TOF bins narrower than ~2.5 voxels are written in aligned
  groups of 4 (16-byte stores). Measured on an RTX A6000 (5.5 M LORs, image 256x256x89): 8.3x
  faster for TOF bins of ~sigma (169 ps bins, 400 ps CTR), 21x for bins of
  sigma / 5, 8.7x for a 50 ps CTR; about 2x on CPUs.
  (`#43 <https://github.com/KUL-recon-lab/libparallelproj/issues/43>`_)

* **Faster TOF sinogram back projection.** The TOF values of a LOR are read once
  into a sliding window in registers (the mirror of the forward projection), instead
  of reading all bins of the TOF window for every image plane; buffer size and load
  width are chosen as for the forward projection. Measured on a desktop GPU (5.5 M
  LORs, image 256x256x89, planes fastest / axial image axis last): 1.26x faster for
  TOF bins of ~sigma (169 ps bins, 400 ps CTR), 4.6x for bins of sigma / 5, 5.3x for
  a 50 ps CTR; for wide TOF bins and for the 50 ps CTR, the TOF back projection then
  takes about as long as the non-TOF back projection. (With the radial bins fastest and the axial
  axis last, wide TOF bins are ~20 % slower, narrow bins 1.5-5x faster.)
  (`#44 <https://github.com/KUL-recon-lab/libparallelproj/issues/44>`_)

* **New documentation section "Performance: sinogram order and image layout"** and
  options ``--lor_order`` / ``--axial_axis`` of ``scripts/benchmark_tof_sinogram.py``:
  on GPUs, a sinogram order with the planes fastest together with the axial direction
  as the last image axis is up to ~20x faster than unfavorable combinations.
  (`#44 <https://github.com/KUL-recon-lab/libparallelproj/issues/44>`_)

* **TOF projectors: one code base for all kernels.** The four TOF workers (sinogram /
  listmode, forward / back) are templates in the TOF kernel type and share the LOR geometry
  (``src/joseph3d_lor_geometry.h``); the listmode workers were rewritten on it. TOF
  sinogram and listmode projectors with degenerate TOF parameters (e.g. sigma <= 0) now
  give zero TOF contributions (previously NaN for the sinogram projectors).
  (`#46 <https://github.com/KUL-recon-lab/libparallelproj/issues/46>`_)

* **Example gallery reorganized** into three sections: "Getting started" (non-TOF, TOF
  sinogram and TOF listmode projections with a 2D geometry, and a new example on the
  conventions of the arguments; a new example on TOF projections with a tabulated kernel:
  a Gaussian as a table and a non-Gaussian kernel with the same FWHM and wider tails),
  "What the projectors compute" (new examples on line
  integrals and the adjointness of all projector pairs, and on the TOF kernel: truncation
  with ``num_sigmas``, TOF bin width, sum over the TOF bins) and "PyTorch, GPUs and
  performance" (a simpler PyTorch layer example that fits an image with Adam; the non-TOF
  and TOF sinogram multi-GPU examples merged into one, with a schematic of synchronous vs.
  asynchronous calls; event sorting and a load balancing schematic in the multi-GPU
  listmode example). Complete reconstructions are shown in the examples of parallelproj;
  the listmode OSEM recipe of the practical guide is reduced to the sorting of the events.
  (`#57 <https://github.com/KUL-recon-lab/libparallelproj/issues/57>`_)

* **Truncated TOF kernel in all TOF projectors.** The weight of a TOF bin is the
  integral of the Gaussian TOF kernel truncated at ``num_sigmas`` sigma over the
  bin, normalized such that the weights of all bins overlapping the kernel support
  sum to 1. Previously the full Gaussian bin integrals of all bins within
  ``floor``/``ceil`` of the support were used, so a bin entering or leaving the
  window changed the weights by a jump, and a rounding difference of the TOF
  position could flip it (differences up to ~3e-4 between CPU and GPU or between
  forward and back projection). The weights are now continuous in the TOF
  position, the sum over the TOF bins of a sinogram projection equals the non-TOF
  projection (if the TOF bins cover the support), and the TOF listmode projectors
  use the same weights as the sinogram projectors: a listmode event gets exactly
  the value of its TOF sinogram bin (previously the listmode weights of an event
  were normalized over the image planes).
  (`#43 <https://github.com/KUL-recon-lab/libparallelproj/issues/43>`_)

* **Synchronous CUDA calls no longer wait for the whole GPU.** Without a
  stream, a projector call now waits only for its own (legacy default) stream
  instead of calling ``cudaDeviceSynchronize()``. Results are still complete on
  return, but the call no longer waits for unrelated work on other
  (non-blocking) streams, e.g. the gradient all-reduce of PyTorch DDP.
  (`#41 <https://github.com/KUL-recon-lab/libparallelproj/issues/41>`_)

* **Python bindings: ``device_id`` defaults to -1 (automatic).** For GPU input
  arrays the projectors now run on the GPU of the arrays; an explicit
  ``device_id`` that does not match it raises a ``ValueError``. For CPU input
  arrays, -1 means the current CUDA device (previously always device 0). The C
  API is unchanged.
  (`#39 <https://github.com/KUL-recon-lab/libparallelproj/issues/39>`_)

Fixed
^^^^^

* **Python bindings: complete device checks.** A CPU-only build accepted GPU
  arrays (as long as all of them were on the same GPU) and dereferenced device
  pointers on the host; it now raises a ``ValueError``. With several GPUs,
  arrays on a GPU other than ``device_id`` (default 0) were processed by a
  kernel on the wrong GPU. ``tof_sigma`` and ``tof_center_offset`` were not
  part of the device checks; they can now be CPU arrays or arrays on the GPU of
  the other input arrays. All projector bindings use one shared check.
  The CUDA projectors now also restore the caller's current CUDA device after
  switching to ``device_id`` (previously the current device of the process was
  left changed, so e.g. new CuPy arrays were created on that device).
  (`#39 <https://github.com/KUL-recon-lab/libparallelproj/issues/39>`_)

* **TOF listmode projectors: the TOF window now includes the TOF bin width.**
  The listmode projectors only used image planes within
  ``num_sigmas * tof_sigma`` of the center of the event's TOF bin, ignoring that
  the effective TOF kernel (the Gaussian integrated over the bin) extends half a
  bin further. For TOF kernels that are narrow compared to the bin width, the
  listmode projectors therefore sampled the image near the bin center instead of
  integrating over the bin (e.g. 26 % difference to the TOF sinogram projector
  for sigma = 0.1 mm and 4 mm bins). The listmode projectors now use the same
  (plane, TOF bin) pairs as the TOF sinogram projectors
  (``|it_f - it| < num_sigmas * tof_sigma / tof_bin_width + 1``). Results change
  slightly (~0.1 %) also for wider kernels.
  (`#37 <https://github.com/KUL-recon-lab/libparallelproj/issues/37>`_)

* **TOF listmode projectors: no more NaN when no image plane has a non-zero TOF
  weight.** The event normalization divided by the sum of the TOF weights of
  the image planes without checking that it is non-zero. With voxels larger
  than the TOF bins and a very narrow TOF kernel, some TOF bins contain no
  voxel-center plane: the forward projection returned NaN and the back
  projection added NaN to every voxel along the LOR. Such events now have no
  contribution (forward: 0, back: skipped), as in the TOF sinogram projectors.
  (`#35 <https://github.com/KUL-recon-lab/libparallelproj/issues/35>`_)

* **TOF sinogram back projector: LORs whose TOF bins sum to zero are no longer
  skipped.** The early exit for LORs without data tested the sum over the TOF
  bins instead of whether all bins are zero. With signed input (e.g. gradients,
  difference sinograms) a LOR such as ``[..., +1, ..., -1, ...]`` was silently
  not back projected, breaking the adjointness of the TOF sinogram projector
  pair. Non-negative data was not affected. (`#33 <https://github.com/KUL-recon-lab/libparallelproj/issues/33>`_)

* **TOF projectors: the TOF center offset now always shifts towards the LOR end
  point.** As documented, a positive ``tof_center_offset`` shifts the central
  TOF bin from the LOR midpoint towards ``lor_end``. The four TOF workers
  (sinogram and listmode, forward and back) applied the offset along the
  principal axis direction instead, so for LORs with
  ``lor_end[dir] < lor_start[dir]`` (``dir`` = principal axis) the shift went
  towards ``lor_start``. **Results change for non-zero offsets on those LORs**;
  zero offsets are unaffected. If you calibrated offsets against the previous
  behavior, negate them for LORs with ``lor_end[dir] < lor_start[dir]``.
  Swapping start and end point of a LOR now requires mirroring the TOF bin
  index (``i -> N - 1 - i``) *and* negating its offset to obtain the same
  projection. New tests: ``tests/test_tof_center_offset.py``.

v2.0.7 (2026-07-08)
-------------------

Fixed
^^^^^

* **Joseph projectors: eliminate single-precision drift along the ray.** The
  forward/back workers now recompute the ray/voxel-plane intersection
  coordinates directly per plane (``i_f = i*a + b``) instead of accumulating
  them incrementally (``i_f += a``). The incremental update accumulated float32
  round-off that grew from the entry toward the exit of the image (up to
  ~1e-2 voxel on a large field of view). Projected values can therefore shift
  very slightly (~1e-3 relative) versus previous versions. Applied to all six
  workers (non-TOF and TOF, sinogram and listmode, forward and back), preserving
  the forward/back adjoint relationship.

* **TOF sinogram projectors: fixed a possible buffer overflow.** The per-plane
  TOF-weight loop could write past the fixed ``tof_weights[MAX_NUM_TOF_WEIGHTS]``
  buffer when the requested TOF window exceeded ``MAX_NUM_TOF_WEIGHTS`` bins
  (e.g. very fine TOF binning) -- undefined behavior. The window is now clamped
  to at most ``MAX_NUM_TOF_WEIGHTS`` bins centered on the ray's TOF position.

* **Forward projectors now always initialize their output.** For LORs/events
  that miss the image volume the output element is now set to 0 (non-TOF, TOF
  sinogram and TOF listmode). Previously a missed LOR left the output element
  unwritten, so it retained whatever was in the (possibly uninitialized) output
  buffer unless the caller pre-zeroed it.

* ``ray_cube_intersection_joseph`` hardening:

  - the single-plane guard uses ``floorf`` consistently (was ``(int)``
    truncation), so grazing rays entering at the image boundary face are no
    longer dropped;

  - rays parallel to an axis (``dr[k] == 0``, e.g. in-plane / direct-plane LORs)
    are handled explicitly instead of via ``1/0`` -> inf/NaN arithmetic, making
    the test well-defined also under ``-ffast-math`` / ``-ffinite-math-only``;

  - zero-length LORs (``xstart == xend``) are detected and treated as
    "no intersection" instead of producing ``0/0 = NaN``.

* **TOF listmode projectors: guard against degenerate TOF parameters.**
  Non-positive or non-finite ``tof_bin_width`` / ``sigma`` / ``num_sigmas`` are
  now rejected per event (they previously could divide by zero and yield
  out-of-range plane indices).

* The adjoint bilinear interpolation helpers no longer ``reinterpret_cast`` the
  image pointer to ``float *`` (which silently assumed ``T == float``);
  ``atomic_sum`` is now a template, so the helpers are correct for any
  floating-point element type.

v2.0.6 (2026-06-10)
-------------------

Changed
^^^^^^^

* The project version is now defined in a single ``VERSION`` file at the repo
  root (instead of being derived from ``git describe``); release tags must
  match it, enforced via the ``tag-release`` pixi task and a CI check.

Fixed
^^^^^

* Better checking of CUDA errors: failures of ``cudaMalloc``, ``cudaMemcpy``,
  kernel launches and ``cudaDeviceSynchronize`` now raise exceptions (visible
  as ``RuntimeError`` in Python), device memory is freed via RAII on all error
  paths, and stale CUDA error states can no longer be misattributed to later
  calls.

v2.0.5 (2026-03-25)
-------------------

Fixed
^^^^^

* Fix bug in TOF listmode forward and backprojector such that only image planes are taken that where the ray intersects the image volume. 
  Now the behavior of sinogram and LM TOF projectors should be very close for all LORs and the sum over TOF should be very close to non-TOF.

v2.0.4 (2026-03-13)
-------------------

Fixed
^^^^^

* remove cuda arch auto detection magic (conda-forge sets CUDAARCHS env variable)

* improve install docs

v2.0.3 (2026-03-05)
-------------------

Fixed
^^^^^

* bugfix to support all cuda 12.x versions (cudaMemLocation)

* improved auto version detection from git in build process


v2.0.2 (2026-03-04)
-------------------

Fixed
^^^^^

* better default install directories of python bindings compatible with conda-forge


v2.0.1 (2026-03-04)
-------------------

Fixed
^^^^^

* add VERSION and SOVERSION number to build of shared library libparallelproj

v2.0.0 (2026-03-03)
-------------------

Added
^^^^^

* direct support for host arrays, cuda managed arrays and cuda device arrays in the C API

* support for even number of TOF bins in TOF projectors

* nanobind Python API using python abi3 (python 3.12+ required) for better compatibility and easier installation

Breaking Changes
^^^^^^^^^^^^^^^^

* **listmode TOF** forward and backward projectors now require the **extra argument** ``num_tof_bins`` to specify the number of TOF bins, which can be even or odd.

* renaming: ``joseph3d_fwd_tof_sino`` to ``joseph3d_tof_sino_fwd``

* renaming: ``joseph3d_back_tof_sino`` to ``joseph3d_tof_sino_back``

* renaming: ``joseph3d_fwd_tof_lm`` to ``joseph3d_tof_lm_fwd``

* renaming: ``joseph3d_back_tof_lm`` to ``joseph3d_tof_lm_back``

* In the **Python API** to all **TOF projectors**, the **order of the TOF related arguments** has changed. ``num_sigmas`` is now last and has a default value of ``3.0``

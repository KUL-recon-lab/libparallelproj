Installation
============

.. note::

   **About version 2.0.0 and earlier releases**

   ``libparallelproj`` version 2.0.0 introduced a significant restructuring of the project. Versions earlier than 2.0.0 came from a different repository called ``parallelproj``, which provided a mixed package containing both:

   - A minimal C and Python API for core 3D projection functions
   - Higher-level Python tools for scanner geometry, sinogram handling, and image reconstruction

   Starting with version 2.0.0, ``libparallelproj`` focuses exclusively on the core projection functions and their APIs. The ``parallelproj-core`` package provides the minimal Python API to the core projectors using the stable Python ABI (python-abi3), ensuring compatibility across Python versions, without the need for recompilation.

   The ``parallelproj`` python package (version 2.0 and later) builds upon ``parallelproj-core`` as the standard API to the projectors, providing higher-level tools for scanner geometry, sinogram handling, and image reconstruction.

   The project consolidation provides a cleaner separation of concerns and improved maintainability.

.. note::

   **Version 3.0** changes the C ABI (new trailing ``stream`` parameter of all projector functions, shared library ``libparallelproj.so.3``): programs built against 2.x have to be rebuilt, their source code compiles unchanged. Python code works unchanged. See "Upgrading from 2.x" in the :doc:`changelog`.


Install from conda-forge (recommended)
--------------------------------------

**conda-forge is the recommended way to install libparallelproj.** Pre-compiled packages are
available for Linux, macOS and Windows, with CPU and CUDA 12 / 13 builds.

.. admonition:: Why conda-forge?

   - **CUDA is handled for you:** the solver selects the CPU, CUDA 12 or CUDA 13 build that
     matches your system and driver, and installs the matching CUDA runtime, shared with other
     GPU packages from conda-forge (CuPy, PyTorch, ...) in the same environment.
   - **Everything from one consistent stack:** the C/C++ library, headers and CMake package
     (for C/C++ code and packages like STIR) and the Python API ``parallelproj-core``.
   - **More platforms:** CUDA builds also for Windows, and CPU builds also for Intel Macs.

We strongly recommend setting up a new conda environment for using ``libparallelproj``.
This ensures that the correct dependencies are installed and prevents conflicts with other packages in existing environments (especially when using CUDA).

C-API only
^^^^^^^^^^

.. code-block:: bash

	conda create -n my_new_env -c conda-forge "libparallelproj>=3"

.. note::

	On systems with a CUDA device, the conda-forge solver should select a CUDA build of ``libparallelproj`` automatically.
	CUDA 12 and 13 builds are available, and the solver should select the correct build.
	In case you want to force a specific build (e.g. CUDA 12 vs CUDA 13 vs CPU), you can use

.. tab-set::

	.. tab-item:: CUDA 12.9

		.. code-block:: bash

			conda create -n my_new_env -c conda-forge cuda-version=12.9 "libparallelproj>=3"

	.. tab-item:: CUDA 13.x

		.. code-block:: bash

			conda create -n my_new_env -c conda-forge cuda-version=13 "libparallelproj>=3"

	.. tab-item:: CPU

		.. code-block:: bash

			conda create -n my_new_env -c conda-forge "libparallelproj>=3=cpu*"


Python API (includes C-API)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Install the conda-forge package ``parallelproj-core``:

.. code-block:: bash

	conda create -n my_new_env -c conda-forge parallelproj-core

.. note::

	``parallelproj-core`` depends on ``libparallelproj``. In case the solver wants to install the wrong build (e.g. CUDA vs CPU), use the note above to force the correct build of ``libparallelproj`` by adding the it as a dependency in the command above, e.g.:

.. tab-set::

	.. tab-item:: CUDA 12.9

		.. code-block:: bash

			conda create -n my_new_env -c conda-forge cuda-version=12.9 parallelproj-core

	.. tab-item:: CUDA 13.x

		.. code-block:: bash

			conda create -n my_new_env -c conda-forge cuda-version=13 parallelproj-core

	.. tab-item:: CPU

		.. code-block:: bash

			conda create -n my_new_env -c conda-forge "libparallelproj=*=cpu*" parallelproj-core



Alternative: install from PyPI (pip), e.g. on Google Colab
-----------------------------------------------------------

Since version 3.1, the Python API ``parallelproj_core`` is also available as wheels on PyPI.
They are meant for environments without conda, above all **Google Colab** (the "Open in Colab"
badges of the examples use them). For regular use, we recommend conda-forge (see above): on PyPI,
you have to choose the build yourself, there are CUDA builds for Linux x86_64 only, and the C/C++
library is not included.

Choose **one** of the three packages. They install the same module, so do not install more
than one of them in the same environment:

.. tab-set::

	.. tab-item:: CPU

		.. code-block:: bash

			pip install parallelproj-core

	.. tab-item:: CUDA 12

		.. code-block:: bash

			pip install parallelproj-core-cuda12

	.. tab-item:: CUDA 13

		.. code-block:: bash

			pip install parallelproj-core-cuda13

- ``parallelproj-core`` (CPU, OpenMP): Linux x86_64 and aarch64, macOS arm64 (macOS 11 or newer),
  Windows x86_64.
- ``parallelproj-core-cuda12`` / ``parallelproj-core-cuda13``: Linux x86_64 with an NVIDIA GPU.
  The CUDA runtime is included, only the NVIDIA driver is needed: a driver supporting CUDA 12
  (e.g. Google Colab) or CUDA 13 (driver 580 or newer). The wheels contain kernels for all GPUs
  from Volta (CUDA 12) / Turing (CUDA 13) to Blackwell.
- Python 3.12 or newer. Check the installation with
  ``python -c "import parallelproj_core as pp; print(pp.__version__, pp.cuda_enabled)"``.
- The wheels contain only the Python module. For the C/C++ library, the headers and the CMake
  package, use the conda-forge packages above.

The gallery examples can be run on Google Colab without installing anything locally: use the
"Open in Colab" badge of each example.


Compile from source
-------------------

For source builds, follow the instructions in the `GitHub project README <https://github.com/KUL-recon-lab/libparallelproj/blob/main/README.md>`_

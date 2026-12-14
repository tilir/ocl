# OpenCL and SYCL examples

The repository root builds the introductory OpenCL examples. The `sycl/`
directory is a separate CMake project for Intel oneAPI DPC++/C++. See
`README.md` and `sycl/README.md` for the available build options and runtime
arguments.

## Build and test

Build the root OpenCL examples with the system OpenCL headers and loader.

```sh
cmake -S . -B build
cmake --build build --parallel
```

`cl_platform` lists the available platforms and devices. The buffer and
vector-add examples require an OpenCL GPU.

Initialize oneAPI before configuring the SYCL build. The deprecation flag
below matches the core SYCL build in CI.

```sh
source /opt/intel/oneapi/setvars.sh
cmake -S sycl -B build/sycl -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS=-Werror=deprecated-declarations
cmake --build build/sycl --parallel
ctest --test-dir build/sycl --output-on-failure
```

- Use `sycl-ls` to check which devices the runtime can see. To exercise the GPU
  through OpenCL, run the tests with `ONEAPI_DEVICE_SELECTOR='opencl:gpu'`. On
  WSL2, the process needs access to `/dev/dxg` to see the GPU.
- For the OpenCL CPU AOT build, configure a separate directory with
  `-DOPENCL_CPU=ON`. The `NATIVE_CPU` option requires a toolchain with the
  experimental Native CPU backend.
- Configure `sycl/tests` directly for queue-free GoogleTests, or enable them
  in the SYCL build with `-DBUILD_HOST_TESTS=ON`.
- `USE_MKL` enables the oneMKL examples. `USE_CIMG` and `USE_BOOST` use the
  vcpkg manifest and require a bootstrapped vcpkg checkout. The optional
  image sampler examples still use the legacy `sycl::image` API and emit
  deprecation warnings with oneAPI 2026.2.

When modifying a SYCL example, use the existing family test harness and
`-verify` to check the device output against the host reference where
supported. For new work-group barriers, use `sycl::group_barrier` in control
flow reached by all work-items in the group.

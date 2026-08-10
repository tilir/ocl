# SYCL experiments

Examples and benchmarks for studying SYCL programming models with the Intel
oneAPI DPC++/C++ compiler. The core build covers vector addition, bitonic sort,
matrix multiplication, histograms, and reductions.

## Directory structure

- `cmake`: shared CMake functions for defining SYCL executables.
- `framework`: queue setup, timing, configuration parsing, common test
  utilities, and queue-free host reference algorithms.
- `vadd`: buffer and USM vector-add variants, including an ESIMD target.
- `bitonic`: buffer, USM, and local-memory bitonic-sort variants.
- `sgemm`: matrix-multiplication variants, including optional oneMKL targets.
- `histogram`: buffer, USM, local-memory, atomic, and subgroup histograms.
- `reduction`: explicit and SYCL reduction variants.
- `tests`: standalone GoogleTests for the queue-free host algorithms.
- `.github/workflows`: compile-only oneAPI CI and host unit-test CI.
- `scripts`: benchmark collection and plotting helpers.
- `txt`: notes and supporting material.

The `filtering`, `rotate`, and `boolmachines` directories use CImg and are not
part of the basic build.

## Config & build

Initialize the oneAPI environment before configuring. CMake selects `icpx` by
default and rejects non-oneAPI compilers for the SYCL targets.

```sh
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Run the registered tests on a machine with a suitable SYCL device:

```sh
ctest --test-dir build --output-on-failure
```

The basic build does not require optional third-party libraries. The following
tested options default to `OFF`:

- `USE_MKL`: build the oneMKL matrix-multiplication targets. This requires an
  installed oneMKL package and a sourced oneAPI environment.
- `BUILD_HOST_TESTS`: build the queue-free GoogleTest unit tests. This requires
  a discoverable GoogleTest CMake package.
- `USE_CIMG`: build the headless image-processing examples. This uses the
  checked-in vcpkg manifest and requires a bootstrapped vcpkg checkout.
- `USE_BOOST`: use Boost.Program_options for command-line parsing. This uses
  the checked-in vcpkg manifest and requires a bootstrapped vcpkg checkout.
- `DUMP_SPIRV`: compile an additional device-only SPIR-V module for every SYCL
  target and write the modules under the build directory's `dumps` folder.
- `NATIVE_CPU`: compile SYCL device code for the Native CPU backend instead of
  the default generic SPIR-V target.
- `OPENCL_CPU`: compile SYCL device code ahead of time for an OpenCL CPU
  runtime using the `spir64_x86_64` target.

Verification, host-reference measurement, and queue ordering are runtime
settings, so they do not require separate build directories. Every example
accepts these flags:

- `-verify`: compare device results with a host reference where supported;
- `-measure-host`: execute and time the host reference;
- `-in-order`: create an in-order SYCL queue.

For example:

```sh
./build/sgemm/matmult_local -verify -measure-host -in-order
```

To build executables and device-only SPIR-V modules together:

```sh
cmake -S . -B build-spirv \
  -DCMAKE_BUILD_TYPE=Release \
  -DDUMP_SPIRV=ON
cmake --build build-spirv --parallel
```

The modules are written as `build-spirv/dumps/<target>.spv`. A single module
can be requested with its `<target>_SPV` build target, for example:

```sh
cmake --build build-spirv --target vectoradd_SPV
```

Non-quiet runs report `Queue ordering: in-order` or `out-of-order` after the
queue is constructed.

To build for the Native CPU backend:

```sh
cmake -S . -B build-native-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DNATIVE_CPU=ON
cmake --build build-native-cpu --parallel

./build-native-cpu/vadd/vectoradd -verify
```

Native CPU builds select `sycl::backend::ext_oneapi_native_cpu` directly in the
framework, so `ONEAPI_DEVICE_SELECTOR` is not normally needed. The environment
variable can still restrict the devices visible to the application; filtering
out `native_cpu:cpu` will make queue creation fail.

The Native CPU backend is distinct from the OpenCL CPU backend. This
experimental backend is not included in every Intel oneAPI compiler package.
If it is absent, use an upstream DPC++ toolchain built with `--native_cpu`:

```sh
cmake -S . -B build-native-cpu \
  -DNATIVE_CPU=ON \
  -DCMAKE_CXX_COMPILER=/path/to/dpcpp/bin/clang++
```

CMake verifies the compiler, Native CPU libclc files, and runtime linkage while
configuring and reports a focused error if the selected toolchain is incomplete.

To build ahead of time for the OpenCL CPU backend:

```sh
cmake -S . -B build-opencl-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENCL_CPU=ON
cmake --build build-opencl-cpu --parallel

./build-opencl-cpu/vadd/vectoradd -verify
```

The framework selects an OpenCL CPU device directly, so no
`ONEAPI_DEVICE_SELECTOR` setting is normally required. `OPENCL_CPU` and
`NATIVE_CPU` are mutually exclusive and should use separate build directories.

To build the oneMKL examples:

```sh
cmake -S . -B build-mkl -DCMAKE_BUILD_TYPE=Release -DUSE_MKL=ON
cmake --build build-mkl --parallel
```

To build the CImg examples, point CMake at a bootstrapped vcpkg checkout. Use a
fresh build directory because enabling CImg selects the vcpkg toolchain before
compiler initialization:

```sh
cmake -S . -B build-cimg \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CIMG=ON \
  -DVCPKG_ROOT=/path/to/vcpkg
cmake --build build-cimg --parallel
```

These examples do not open windows. They write result images in the working
directory by default. Use `-output=path.jpg` to select the destination or
`-nooutput` for benchmark-only runs. Histogram image mode writes separate
`-red`, `-green`, and `-blue` files beside the requested output path.

To use the Boost.Program_options parser:

```sh
cmake -S . -B build-boost \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_BOOST=ON \
  -DVCPKG_ROOT=/path/to/vcpkg
cmake --build build-boost --parallel
```

`USE_BOOST` and `USE_CIMG` can be enabled together. The vcpkg manifest uses
separate features, so each option installs only its own dependency set.

The host-only unit tests can also be configured independently, without oneAPI:

```sh
cmake -S tests -B build-host-tests -DCMAKE_BUILD_TYPE=Release
cmake --build build-host-tests --parallel
ctest --test-dir build-host-tests --output-on-failure
```

## Framework reference

Each example family has a `<family>_testers.hpp` header containing its common
configuration, abstract operation, host reference wrapper, benchmark harness,
and command-line test sequence. `framework/testers.hpp` provides shared queue
creation and reporting utilities.

A device implementation derives from the family interface and implements its
call operator. For example, the bitonic-sort interface is:

```cpp
template <typename T> class BitonicSort {
public:
  using type = T;
  virtual EvtRet_t operator()(T *data, std::size_t size) = 0;
  // Queue accessors and virtual destructor omitted here.
};
```

An implementation accepts the queue and parsed family configuration, then
returns the events used for profiling:

```cpp
template <typename T>
class BitonicSortBuf : public sycltesters::BitonicSort<T> {
public:
  BitonicSortBuf(sycl::queue &queue, sycltesters::bitonicsort::Config config);
  sycltesters::EvtRet_t operator()(T *data, std::size_t size) override;
};
```

The executable delegates setup, input generation, timing, optional host
measurement, and verification to the family test sequence:

```cpp
int main(int argc, char **argv) {
  sycltesters::test_sequence<BitonicSortBuf<int>>(argc, argv);
}
```

The same pattern is used by vector addition, SGEMM, histograms, and reductions.
Queue-free reference implementations shared by the benchmark wrappers and
GoogleTests are in `framework/host_reference.hpp`.

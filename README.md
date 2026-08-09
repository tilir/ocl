## OpenCL experiments

### Basic examples in the root folder

Some very basic OpenCL programs to use in introductory courses, etc.

They require OpenCL headers and a loader library. Build them with:

```sh
cmake -S . -B build
cmake --build build
```

This creates `cl_platform`, `cl_justbuf_c`, `cl_justbuf_cpp`, and
`cl_vectoradd`. Running the buffer and vector examples also requires an
available OpenCL GPU device.

### SYCL examples

SYCL examples are more structured and placed in the `sycl` subfolder with
their own readme and build system.

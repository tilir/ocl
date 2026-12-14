//------------------------------------------------------------------------------
//
// Basically SYCL have 4 programming models (SYCL 1.2.1, 3.6)
//   * Data parallel kernels
//   * Work-group data parallel kernels
//   * Hierarchical data parallel kernels
//   * Kernels that are not launched over parallel instances
//
// Also there are 4 types of index space classes
//   * sycl::id      -- contains a single (global) id
//   * sycl::item    -- contains the global id and local id
//   * sycl::nd_item -- contains the global id, local id and work-group id
//   * sycl::group   -- contains work-group id and methods on wg
//
// This file shows everything
// It is intentionally straightforward
//
// This implementation uses streams
//
// Use -DWGSERR to demonstrate an invalid work-group size.
// Use -DUSEGPU to select a GPU instead of a CPU.
//
//------------------------------------------------------------------------------
//
// This file is licensed after LGPL v3
// Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
//
//------------------------------------------------------------------------------

#include "framework/syclconst.hpp"

#include <algorithm>
#include <iostream>
#include <vector>

#ifndef SIZE
#define SIZE 1024 * 10
#endif

class simple_dpc_1d;
class wg_dpc_1d;
class hier_dpc_1d;

void progmodels() {
#ifdef USEGPU
  sycl::queue deviceQueue{sycl::gpu_selector_v};
#else
  sycl::queue deviceQueue{sycl::cpu_selector_v};
#endif

  std::cout << "Welcome to SYCL programming models" << std::endl;
  std::cout << "Selected device:" << std::endl;

  // some device information
  auto device = deviceQueue.get_device();
  std::cout << "  " << device.get_info<sycl::info::device::name>()
            << std::endl;
  std::cout << "  "
            << "Driver version: "
            << device.get_info<sycl::info::device::driver_version>()
            << std::endl;
  std::cout << "  "
            << device.get_info<sycl::info::device::version>()
            << std::endl;
  std::cout << "Compute configuration for " << SIZE
            << " elements:" << std::endl;

  const size_t max_work_group_size =
      device.get_info<sycl::info::device::max_work_group_size>();
  const size_t work_group_size = std::min(max_work_group_size, size_t{256});
  size_t num_work_groups = (SIZE + work_group_size - 1) / work_group_size;
  std::cout << "  work group size:  " << work_group_size << std::endl;
  std::cout << "  number of groups: " << num_work_groups << std::endl;

  {
    std::cout << "--- offload #1 ---" << std::endl;

    // simples possible buffer for just 1 element
    int counter = 0;
    auto counter_buf = sycl::buffer<int, 1>(&counter, 1);

    // offload #1
    deviceQueue.submit([&](sycl::handler &cgh) {
      // atomic access to counter_buf
      auto counter_d = counter_buf.get_access<sycl_read_write>(cgh);
      sycl::stream out(4096, 256, cgh);

      // data parallel kernel with single 1d range parameter
      cgh.parallel_for<class simple_dpc_1d>(
          sycl::range<1>{SIZE}, [=](sycl::id<1> work_item) {
            int wid = work_item[0];

            // we can not use stdout, because accessing non-const global
            // variable is not allowed within SYCL device code
            if ((wid % 500) == 0)
              out << "id: " << wid << sycl::endl;
            global_atomic_ref<int>{counter_d[0]}.fetch_add(1);
          });
    });

    auto counter_h = counter_buf.get_host_access(sycl::read_only);
    std::cout << "counter: " << counter_h[0] << std::endl;
    std::cout << "expected counter: " << SIZE << std::endl;
  }

  {
    std::cout << "--- offload #2 ---" << std::endl;

    // simplest possible buffer for just 1 element
    int counter = 0;
    auto counter_buf = sycl::buffer<int, 1>(&counter, 1);

    // offload #2
    deviceQueue.submit([&](sycl::handler &cgh) {
      // atomic access to counter_buf
      auto counter_d = counter_buf.get_access<sycl_read_write>(cgh);
      sycl::stream out(4096, 256, cgh);

      // workgroup data parallel kernel with 1d nd_range parameter and
      // global/local ranges
#ifdef WGSERR
      const size_t wgs = max_work_group_size + 1;
#else
      const size_t wgs = work_group_size;
#endif
      const size_t groups = (SIZE + wgs - 1) / wgs;
      cgh.parallel_for<class wg_dpc_1d>(
          sycl::nd_range<1>{sycl::range<1>(groups * wgs), sycl::range<1>(wgs)},
          [=](sycl::nd_item<1> work_item) {
            int gid = work_item.get_global_id(0);
            if (gid >= SIZE)
              return;
            int lid = work_item.get_local_id(0);
            int wid = work_item.get_group(0);
            if ((gid % 500) == 0)
              out << "gid: " << gid << ", lid: " << lid << ", wid: " << wid
                  << sycl::endl;
            global_atomic_ref<int>{counter_d[0]}.fetch_add(1);
          });
    });

    auto counter_h = counter_buf.get_host_access(sycl::read_only);
    std::cout << "counter: " << counter_h[0] << std::endl;
    std::cout << "expected counter: " << SIZE << std::endl;
  }

  {
    std::cout << "--- offload #3 ---" << std::endl;

    // simplest possible buffer for just 1 element
    int counter = 0;
    auto counter_buf = sycl::buffer<int, 1>(&counter, 1);

    // offload #3
    deviceQueue.submit([&](sycl::handler &cgh) {
      // atomic access to counter_buf
      auto counter_d = counter_buf.get_access<sycl_read_write>(cgh);
      sycl::stream out(4096, 256, cgh);

      // hierarchical data parallel kernel with 1d nd_range parameter and
      // explicit group/item loops
      cgh.parallel_for_work_group<class hier_dpc_1d>(
          sycl::range<1>{num_work_groups},
          sycl::range<1>{work_group_size}, [=](sycl::group<1> group) {
            int wid = group.get_group_id(0);
            group.parallel_for_work_item([&](sycl::h_item<1> item) {
              int gid = item.get_global_id(0);
              if (gid >= SIZE)
                return;
              int lid = item.get_local_id(0);
              if ((wid % 500) == 0)
                out << "group id: " << wid << " gid: " << gid << " lid: " << lid
                    << sycl::endl;
              global_atomic_ref<int>{counter_d[0]}.fetch_add(1);
            });
          });
    });

    auto counter_h = counter_buf.get_host_access(sycl::read_only);
    std::cout << "counter: " << counter_h[0] << std::endl;
    std::cout << "expected counter: " << SIZE << std::endl;
  }
}

int main() {
  try {
    progmodels();
  } catch (sycl::exception const &err) {
    std::cerr << "ERROR: " << err.what() << ":\n";
    return -1;
  }
}

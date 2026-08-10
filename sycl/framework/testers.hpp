//------------------------------------------------------------------------------
//
// Generic code to test different variants of sycl programs
// Avoiding tons of boilerplate otherwise
//
// Macros to control things: see comment in CMakeLists.txt
//
//------------------------------------------------------------------------------
//
// This file is licensed after LGPL v3
// Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
//
//------------------------------------------------------------------------------

#pragma once

#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <iterator>
#include <vector>

#include <sycl/sycl.hpp>

#include "dice.hpp"
#include "qstream.hpp"
#include "simplemath.hpp"
#include "syclconst.hpp"
#include "timers.hpp"

namespace sycltesters {

struct RuntimeConfig {
  bool Verify = false;
  bool MeasureHost = false;
  bool InOrder = false;
};

template <typename ParserT> void add_runtime_options(ParserT &Parser) {
  Parser.template add<int>("verify", 0,
                           "verify device results against a host reference");
  Parser.template add<int>("measure-host", 0,
                           "execute and time the host reference");
  Parser.template add<int>("in-order", 0, "create an in-order SYCL queue");
}

template <typename ParserT>
RuntimeConfig read_runtime_config(const ParserT &Parser) {
  RuntimeConfig Config;
  Config.Verify = Parser.exists("verify");
  Config.MeasureHost = Parser.exists("measure-host");
  Config.InOrder = Parser.exists("in-order");
  return Config;
}

template <typename OsTy> OsTy &print_info(OsTy &Os, sycl::device D) {
  auto Name = D.template get_info<info::device::name>();
  auto Version = D.template get_info<info::device::version>();
  auto Vendor = D.template get_info<info::device::vendor>();
  auto DriverVersion = D.template get_info<info::device::driver_version>();
  Os << "Name: " << Name << "\n";
  Os << "Version: " << Version << "\n";
  Os << "Vendor: " << Vendor << "\n";
  Os << "Driver: " << DriverVersion << "\n";
  return Os;
}

inline sycl::queue set_queue(const RuntimeConfig &Config) {
  auto Exception_handler = [](sycl::exception_list e_list) {
    for (std::exception_ptr const &e : e_list)
      std::rethrow_exception(e);
  };

  auto MakeQueue = [&](auto Selector) {
    if (Config.InOrder)
      return sycl::queue{Selector, Exception_handler,
                         {sycl::property::queue::in_order(),
                          sycl::property::queue::enable_profiling()}};
    return sycl::queue{Selector, Exception_handler,
                       {sycl::property::queue::enable_profiling()}};
  };

#ifdef SYCLTESTERS_NATIVE_CPU
  auto NativeCPUSelector = [](const sycl::device &Device) {
    return Device.get_backend() == sycl::backend::ext_oneapi_native_cpu ? 1
                                                                        : -1;
  };
  sycl::queue Q = MakeQueue(NativeCPUSelector);
#elif defined(SYCLTESTERS_OPENCL_CPU)
  auto OpenCLCPUSelector = [](const sycl::device &Device) {
    return Device.get_backend() == sycl::backend::opencl && Device.is_cpu()
               ? 1
               : -1;
  };
  sycl::queue Q = MakeQueue(OpenCLCPUSelector);
#else
  sycl::queue Q = MakeQueue(sycl::default_selector_v);
#endif
  const bool IsInOrder =
      Q.has_property<sycl::property::queue::in_order>();
  qout << "Queue ordering: " << (IsInOrder ? "in-order" : "out-of-order")
       << "\n";
  return Q;
}

template <typename It, typename Os>
void visualize_seq(It Begin, It End, Os &Stream) {
  using Ty = typename std::iterator_traits<It>::value_type;
  std::ostream_iterator<Ty> Out{Stream, " "};
  std::copy(Begin, End, Out);
  Stream << "\n";
}

template <typename It, typename Os>
void visualize_seq_break(It Begin, It End, int N, Os &Stream) {
  using Ty = typename std::iterator_traits<It>::value_type;
  std::ostream_iterator<Ty> Out{Stream, " "};
  auto Dist = std::distance(Begin, End);
  for (int I = 0; I < Dist / N; ++I, std::advance(Begin, N)) {
    std::copy_n(Begin, N, Out);
    Stream << "\n";
  }
  std::copy(Begin, End, Out);
  Stream << "\n";
}

} // namespace sycltesters

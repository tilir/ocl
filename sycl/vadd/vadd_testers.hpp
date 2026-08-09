//------------------------------------------------------------------------------
//
// Generic code to test different variants of vector add
// Avoiding tons of boilerplate otherwise
//
//------------------------------------------------------------------------------
//
// This file is licensed after LGPL v3
// Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
//
//------------------------------------------------------------------------------

#pragma once

#include <cassert>
#include <chrono>
#include <iostream>
#include <vector>

#include <sycl/sycl.hpp>

// problems with boost in OneAPI console on Windows
#ifdef USE_BOOST_OPTPARSE
#include "optparse.hpp"
#else
#include "optparse_alt.hpp"
#endif

#include "testers.hpp"
#include "host_reference.hpp"

namespace sycltesters {

namespace vadd {

constexpr int BLOCK_SIZE = 256;
constexpr int LIST_SIZE = 1024;
constexpr int NREPS = 10;
constexpr int DEF_DETAILED = 0;
constexpr int DEF_QUIET = 0;

struct Config {
  RuntimeConfig Runtime;
  bool Detailed, Quiet = false;
  int Bsz, Size, NReps;
};

inline Config read_config(int argc, char **argv) {
  Config Cfg;
  options::Parser OptParser;
  OptParser.template add<int>("bsz", BLOCK_SIZE, "size of block");
  OptParser.template add<int>("size", LIST_SIZE,
                              "size of vectors in bsz-units");
  OptParser.template add<int>("nreps", NREPS,
                              "number of repetitions in tester loop");
  OptParser.template add<int>("detailed", DEF_DETAILED, "detailed event view");
  OptParser.template add<int>("quiet", DEF_QUIET, "quiet mode for bulk runs");
  add_runtime_options(OptParser);
  OptParser.parse(argc, argv);

  Cfg.Runtime = read_runtime_config(OptParser);

  Cfg.Bsz = OptParser.template get<int>("bsz");
  Cfg.Size = OptParser.template get<int>("size") * Cfg.Bsz;
  Cfg.NReps = OptParser.template get<int>("nreps");
  Cfg.Detailed = OptParser.exists("detailed");
  if (OptParser.exists("quiet")) {
    Cfg.Quiet = true;
    qout.set(Cfg.Quiet);
  }
  return Cfg;
}

inline void dump_config_info(Config &Cfg) {
  qout << "Using vector size = " << Cfg.Size << "\n";
  qout << "Using #of repetitions = " << Cfg.NReps << "\n";
}

} // namespace vadd

template <typename T> class VectorAdd {
  sycl::queue DeviceQueue_;

public:
  using type = T;
  VectorAdd(sycl::queue &DeviceQueue) : DeviceQueue_(DeviceQueue) {}
  virtual EvtRet_t operator()(T const *AVec, T const *BVec, T *CVec,
                              size_t Sz) = 0;
  virtual bool verify(T const *AVec, T const *BVec, T const *CVec,
                      size_t Sz) const {
    for (size_t I = 0; I < Sz; ++I)
      if (CVec[I] != AVec[I] + BVec[I])
        return false;
    return true;
  }
  sycl::queue &Queue() { return DeviceQueue_; }
  const sycl::queue &Queue() const { return DeviceQueue_; }
  virtual ~VectorAdd() {}
};

template <typename T> struct VectorAddHost : public VectorAdd<T> {
public:
  VectorAddHost(sycl::queue &DeviceQueue) : VectorAdd<T>(DeviceQueue) {}
  EvtRet_t operator()(T const *AVec, T const *BVec, T *CVec,
                      size_t Sz) override {
    host_reference::vector_add(AVec, BVec, CVec, Sz);
    return {}; // nothing to construct as event
  }
};

template <typename T> class VectorAddTester {
  std::vector<T> A_, B_, C_;
  VectorAdd<T> &Vadder_;
  Timer Timer_;
  unsigned Sz_;
  unsigned Rep_;
  bool Verify_;

  unsigned long long run(const T *A, const T *B, T *C) {
    auto Events = Vadder_(A, B, C, Sz_);
    auto EventTiming = getTime(Events);
    if (Verify_ && !Vadder_.verify(A, B, C, Sz_))
      throw std::runtime_error("Vector addition verification failed");
    return EventTiming;
  }

public:
  VectorAddTester(VectorAdd<T> &Vadder, int Sz, int Rep, bool Verify = false)
      : Vadder_(Vadder), Sz_(Sz), Rep_(Rep), Verify_(Verify) {
    A_.resize(Sz_);
    B_.resize(Sz_);
    C_.resize(Sz_);
  }

  void initialize() {
    for (int i = 0; i < Sz_; i++) {
      A_[i] = i;
      B_[i] = Sz_ - i;
      C_[i] = 0;
    }
  }

  // to have perf measurements we are doing in loop:
  // C = A + B;
  // A = B + C;
  // B = C + A;
  std::pair<unsigned, unsigned> calculate() {
    // timer start
    unsigned EvtTiming = 0;
    qout << "Nreps = " << Rep_ << "\n";
    Timer_.start();
    // loop
    for (int i = 0; i < Rep_; ++i) {
      EvtTiming += run(A_.data(), B_.data(), C_.data());
      EvtTiming += run(B_.data(), C_.data(), A_.data());
      EvtTiming += run(C_.data(), A_.data(), B_.data());
    }
    Timer_.stop();
    return {Timer_.elapsed(), EvtTiming};
  }
};

template <typename VaddChildT> void test_sequence(int argc, char **argv) {
  try {
    auto Cfg = vadd::read_config(argc, argv);
    qout << "Welcome to vector addition"
         << "\n";
    dump_config_info(Cfg);
    auto Q = set_queue(Cfg.Runtime);
    print_info(qout, Q.get_device());

    if (Cfg.Runtime.MeasureHost) {
      VectorAddHost<int> VaddH{Q}; // Q unused by host implementation
      VectorAddTester<int> TesterH{VaddH, Cfg.Size, Cfg.NReps};
      TesterH.initialize();
      auto ElapsedH = TesterH.calculate();
      qout << "Measured host time: " << ElapsedH.first << "\n";
    }

    VaddChildT Vadd{Q};
    VectorAddTester<typename VaddChildT::type> Tester{
        Vadd, Cfg.Size, Cfg.NReps, Cfg.Runtime.Verify};

    qout << "Initializing"
         << "\n";
    Tester.initialize();

    qout << "Calculating"
         << "\n";
    auto Elapsed = Tester.calculate();

    qout << "Measured time: " << Elapsed.first / 1000.0 << "\n";

    auto ExecTime = Elapsed.second / nsec_per_sec;
    qout << "Pure execution time: " << ExecTime << "\n";

    // Quiet mode output: vector size, elapsed time
    if (Cfg.Quiet) {
      qout.set(!Cfg.Quiet);
      qout << Cfg.Size << " " << ExecTime << "\n";
      qout.set(Cfg.Quiet);
    }
  } catch (sycl::exception const &err) {
    std::cerr << "SYCL ERROR: " << err.what() << "\n";
    abort();
  } catch (std::exception const &err) {
    std::cerr << "Exception: " << err.what() << "\n";
    abort();
  } catch (...) {
    std::cerr << "Unknown error\n";
    abort();
  }
  qout << "Everything is correct"
       << "\n";
}

} // namespace sycltesters

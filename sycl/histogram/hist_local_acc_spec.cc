//------------------------------------------------------------------------------
//
// Histogram with local memory (SYCL vs serial CPU).
// This example demonstrates specialization constants.
//
//------------------------------------------------------------------------------
//
// This file is licensed after LGPL v3
// Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
//
//------------------------------------------------------------------------------

#include <cassert>
#include <iostream>
#include <vector>

#include <sycl/sycl.hpp>

#include "hist_testers.hpp"

using ConfigTy = sycltesters::hist::Config;

// class is used for kernel name
template <typename T> class hist_local_shared_spec;

constexpr static sycl::specialization_id<int> LSZC;
constexpr static sycl::specialization_id<int> GSZC;
constexpr static sycl::specialization_id<int> NumBinsC;
constexpr static sycl::specialization_id<int> NumDataC;

template <typename T>
class HistogrammLocalAccSpec : public sycltesters::Histogramm<T> {
  using sycltesters::Histogramm<T>::Queue;
  unsigned Gsz_, Lsz_;

public:
  HistogrammLocalAccSpec(sycl::queue &DeviceQueue, ConfigTy Cfg)
      : sycltesters::Histogramm<T>(DeviceQueue), Gsz_(Cfg.GlobSz),
        Lsz_(Cfg.LocSz) {}

  sycltesters::EvtRet_t operator()(const T *Data, T *Bins, int NumData,
                                   int NumBins) override {
    assert(Data != nullptr && Bins != nullptr);
    const auto GSZ = Gsz_;
    const auto LSZ = Lsz_;
    const size_t LMEM = NumBins;
    sycltesters::EvtVec_t ProfInfo;
    auto &DeviceQueue = Queue();

    sycl::buffer<T, 1> BufferData(Data, NumData);
    sycl::buffer<T, 1> BufferBins(Bins, NumBins);

    // note local buffer is of NumBins but local iteration size is of LSZ
    using LTy = sycl::local_accessor<T, 1>;
    sycl::range<1> LocalMemorySize{LMEM};
    sycl::nd_range<1> DataSz{GSZ, LSZ};

    auto Kb = try_build_specialized_bundle<hist_local_shared_spec<T>>(
        DeviceQueue, [=](auto &Bundle) {
          Bundle.template set_specialization_constant<LSZC>(LSZ);
          Bundle.template set_specialization_constant<GSZC>(GSZ);
          Bundle.template set_specialization_constant<NumBinsC>(NumBins);
          Bundle.template set_specialization_constant<NumDataC>(NumData);
        });

    auto Evt = DeviceQueue.submit([&](sycl::handler &Cgh) {
      if (Kb) {
        Cgh.use_kernel_bundle(*Kb);
      } else {
        Cgh.template set_specialization_constant<LSZC>(LSZ);
        Cgh.template set_specialization_constant<GSZC>(GSZ);
        Cgh.template set_specialization_constant<NumBinsC>(NumBins);
        Cgh.template set_specialization_constant<NumDataC>(NumData);
      }
      auto Data = BufferData.template get_access<sycl_read>(Cgh);
      auto Bins = BufferBins.template get_access<sycl_read_write>(Cgh);

      LTy LocalHist{LocalMemorySize, Cgh};
      auto KernHist = [=](sycl::nd_item<1> WorkItem, sycl::kernel_handler Kh) {
        const int N = WorkItem.get_global_id(0);
        const int L = WorkItem.get_local_id(0);
        const int LSZK = Kh.template get_specialization_constant<LSZC>();
        const int GSZK = Kh.template get_specialization_constant<GSZC>();
        const int NumBinsK =
            Kh.template get_specialization_constant<NumBinsC>();
        const int NumDataK =
            Kh.template get_specialization_constant<NumDataC>();

// zero-out local memory
#pragma unroll
        for (int I = L; I < NumBinsK; I += LSZK)
          LocalHist[I] = 0;
        sycl::group_barrier(WorkItem.get_group());

        // building local histograms
        for (int I = N; I < NumDataK; I += GSZK)
          local_atomic_ref<T>(LocalHist[Data[I]]).fetch_add(1);
        sycl::group_barrier(WorkItem.get_group());

// combining all local histograms
#pragma unroll
        for (int I = L; I < NumBinsK; I += LSZK) {
          const T LocalData = LocalHist[I];
          global_atomic_ref<T>(Bins[I]).fetch_add(LocalData);
        }
      };

      Cgh.parallel_for<class hist_local_shared_spec<T>>(DataSz, KernHist);
    });

    ProfInfo.emplace_back(Evt, "Calculate histogramm");
    DeviceQueue.wait();
    return ProfInfo;
  }
};

int main(int argc, char **argv) {
  sycltesters::test_sequence<HistogrammLocalAccSpec<int>>(argc, argv);
}

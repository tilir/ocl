//------------------------------------------------------------------------------
//
// Matrix multiplication with local memory kernel (SYCL vs serial CPU).
// Uses shared memory instead of buffers.
// Demonstrates specialization constants with a kernel-bundle fast path.
//
// try: matmult_local_shared.exe -lsz=16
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

#include "sgemm_testers.hpp"

// class is used for kernel name
template <typename T> class mmult_local_shared_spec;

constexpr sycl::specialization_id<int> AYC;
constexpr sycl::specialization_id<int> BYC;
constexpr sycl::specialization_id<int> LSZC;

using ConfigTy = sycltesters::sgemm::Config;

template <typename T>
class MatrixMultLocalSharedSpec : public sycltesters::MatrixMult<T> {
  using sycltesters::MatrixMult<T>::Queue;
  ConfigTy Cfg_;

public:
  MatrixMultLocalSharedSpec(sycl::queue &DeviceQueue, ConfigTy Cfg)
      : sycltesters::MatrixMult<T>(DeviceQueue), Cfg_(Cfg) {}

  sycltesters::EvtRet_t operator()(const T *Aptr, const T *Bptr, T *Cptr,
                                   size_t AX, size_t AY, size_t BY) override {
    assert(Aptr != nullptr && Bptr != nullptr && Cptr != nullptr);
    const auto LSZ = Cfg_.Lsz; // avoid implicit capture of this
    if ((AY % LSZ) != 0)
      throw std::runtime_error("Expect local size = multiple of AY");
    sycltesters::EvtVec_t ProfInfo;
    auto &DeviceQueue = Queue();

    auto *A = sycl::malloc_shared<T>(AX * AY, DeviceQueue);
    auto *B = sycl::malloc_shared<T>(AY * BY, DeviceQueue);
    auto *C = sycl::malloc_shared<T>(AX * BY, DeviceQueue);
    // alternative:
    // auto EvtCpyA = DeviceQueue.copy(Aptr, A, AX * AY);
    std::copy(Aptr, Aptr + AX * AY, A);
    std::copy(Bptr, Bptr + AY * BY, B);
    std::fill(Cptr, Cptr + AX * BY, 0);

    sycl::range<2> BlockSize{LSZ, LSZ};
    sycl::nd_range<2> Range{sycl::range<2>{AX, BY}, BlockSize};

    auto Kb = try_build_specialized_bundle<mmult_local_shared_spec<T>>(
        DeviceQueue, [=](auto &Bundle) {
          Bundle.template set_specialization_constant<AYC>(AY);
          Bundle.template set_specialization_constant<BYC>(BY);
          Bundle.template set_specialization_constant<LSZC>(LSZ);
        });

    auto Evt = DeviceQueue.submit([&](sycl::handler &Cgh) {
      // local memory
      using LTy = sycl::local_accessor<T, 2>;
      LTy Asub{BlockSize, Cgh}, Bsub{BlockSize, Cgh};

      if (Kb) {
        Cgh.use_kernel_bundle(*Kb);
      } else {
        Cgh.template set_specialization_constant<AYC>(AY);
        Cgh.template set_specialization_constant<BYC>(BY);
        Cgh.template set_specialization_constant<LSZC>(LSZ);
      }

      auto KernMul = [=](sycl::nd_item<2> It, sycl::kernel_handler Kh) {
        const int Row = It.get_local_id(0);
        const int Col = It.get_local_id(1);
        const int AYK = Kh.template get_specialization_constant<AYC>();
        const int BYK = Kh.template get_specialization_constant<BYC>();
        const int LSZK = Kh.template get_specialization_constant<LSZC>();

        const int GlobalRow = LSZK * It.get_group(0) + Row;
        const int GlobalCol = LSZK * It.get_group(1) + Col;

        const int NumTiles = AYK / LSZK;

        T Sum = 0;
        for (int Tile = 0; Tile < NumTiles; Tile++) {
          const int TiledRow = LSZK * Tile + Row;
          const int TiledCol = LSZK * Tile + Col;
          Asub[Row][Col] = A[GlobalRow * AYK + TiledCol];
          Bsub[Row][Col] = B[TiledRow * BYK + GlobalCol];
          sycl::group_barrier(It.get_group());

#pragma unroll
          for (int K = 0; K < LSZK; K++)
            Sum += Asub[Row][K] * Bsub[K][Col];
          sycl::group_barrier(It.get_group());
        }
        C[GlobalRow * BYK + GlobalCol] = Sum;
      };

      Cgh.parallel_for<class mmult_local_shared_spec<T>>(Range, KernMul);
    });

    ProfInfo.push_back(Evt);
    Evt.wait();

    // copy back
    std::copy(C, C + AX * BY, Cptr);
    sycl::free(A, DeviceQueue);
    sycl::free(B, DeviceQueue);
    sycl::free(C, DeviceQueue);
    return ProfInfo;
  }
};

int main(int argc, char **argv) {
  sycltesters::test_sequence<MatrixMultLocalSharedSpec<float>>(argc, argv);
}

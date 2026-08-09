//------------------------------------------------------------------------------
//
// Generic code to test different variants of histogram
// Avoiding tons of boilerplate otherwise
//
// Options to control things:
// -bsz=<bsz> : block size
// -sz=<sz> : data size (in bsz-units)
// -hsz=<hsz> : number of buckets
// -gsz=<g> : global iteration space (in bsz-units)
// -lsz=<l> : local iteration space
// -zero : fill hist with zeroes for debug
// -vis : visualize hist (use wisely) available only in measure_normal
// -quiet : quiet mode for bulk runs
//
// Special visualization part:
// -img=path : path to image to build realistics hist
// -bwidth=<bwidth> : width of columns in visualized hist
//
// Try:
// > hist_naive.exe -sz=16 -bsz=1 -gsz=8 -hsz=4 -lsz=2 -vis=1 -zero=1
// > hist_naive.exe -img=..\favn.jpg -hsz=260
//
// Perf measures for TGLLP:
// > hist_local.exe -sz=200000 -zero=1
// pure exec time on GPU ~= 0.09
// > hist_naive.exe -sz=200000 -zero=1
// pure exec time on GPU ~= 0.4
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

#ifdef USE_BOOST_OPTPARSE
#include "optparse.hpp"
#else
#include "optparse_alt.hpp"
#endif

#ifdef CIMG_ENABLE
#include "drawer.hpp"
#endif
#include "testers.hpp"
#include "host_reference.hpp"

namespace sycltesters {

namespace hist {

constexpr int DEF_BSZ = 1024;
constexpr int DEF_SZ = 8192; // data size in blocks
constexpr int DEF_HSZ = 256;
constexpr int DEF_GSZ = 64; // global iteration space in blocks
constexpr int DEF_LSZ = 32;
constexpr int DEF_BWIDTH = 2;
constexpr int DEF_VIS = 0;
constexpr int DEF_ZEROOUT = 0;
constexpr int DEF_DETAILED = 0;
constexpr int DEF_QUIET = 0;

struct Config {
  RuntimeConfig Runtime;
  bool Vis, Zero, Detailed, Quiet, WriteOutput;
  int Block, Sz, HistSz, GlobSz, LocSz, BWidth;
  std::string Image, OutputPath;
};

inline Config read_config(int argc, char **argv) {
  Config Cfg;
  options::Parser OptParser;
  OptParser.template add<int>("bsz", DEF_BSZ, "block size");
  OptParser.template add<int>("sz", DEF_SZ,
                              "data size (in bsz-element blocks)");
  OptParser.template add<int>("hsz", DEF_HSZ, "number of buckets");
  OptParser.template add<int>("gsz", DEF_GSZ,
                              "global iteration space (in bsz-element blocks)");
  OptParser.template add<int>("lsz", DEF_LSZ, "local iteration space");
  OptParser.template add<int>("vis", DEF_VIS, "visualize histogram");
  OptParser.template add<std::string>("img", "",
                                      "pass image path to load image");
  OptParser.template add<int>("bwidth", DEF_BWIDTH,
                              "bin width for hist visualization");
  OptParser.template add<std::string>("output", "histogram-output.jpg",
                                      "histogram image path");
  OptParser.template add<int>("nooutput", 0, "disable histogram image output");
  OptParser.template add<int>("zero", DEF_ZEROOUT, "fill data with zeroes");
  OptParser.template add<int>("detailed", DEF_DETAILED, "detailed event view");
  OptParser.template add<int>("quiet", DEF_QUIET, "detailed event view");
  add_runtime_options(OptParser);
  OptParser.parse(argc, argv);

  Cfg.Runtime = read_runtime_config(OptParser);

  Cfg.Image = OptParser.template get<std::string>("img");
  Cfg.Block = OptParser.template get<int>("bsz");
  Cfg.Sz = OptParser.template get<int>("sz") * Cfg.Block;
  Cfg.HistSz = OptParser.template get<int>("hsz");
  Cfg.GlobSz = OptParser.template get<int>("gsz") * Cfg.Block;
  Cfg.LocSz = OptParser.template get<int>("lsz");
  Cfg.BWidth = OptParser.template get<int>("bwidth");
  Cfg.OutputPath = OptParser.template get<std::string>("output");
  Cfg.WriteOutput = !OptParser.exists("nooutput");
  Cfg.Vis = OptParser.exists("vis");
  Cfg.Zero = OptParser.exists("zero");
  Cfg.Detailed = OptParser.exists("detailed");
  Cfg.Quiet = OptParser.exists("quiet");

  if (Cfg.Quiet) {
    Cfg.Vis = false; // quiet implies novis of course
    Cfg.WriteOutput = false;
    qout.set(Cfg.Quiet);
  }

  return Cfg;
}

inline void dump_config_info(Config &Cfg) {
  if (Cfg.Block < 1 || Cfg.Sz < 1 || Cfg.HistSz < 1 || Cfg.GlobSz < 1 ||
      Cfg.LocSz < 1) {
    std::cerr << "Wrong parameters (expect all sizes >= 1)\n";
    std::terminate();
  }

#ifndef CIMG_ENABLE
  if (!Cfg.Image.empty()) {
    std::cerr << "You need build with CImg support to use this option\n";
    std::terminate();
  }
#endif

  qout << "Block size: " << Cfg.Block << std::endl;
  qout << "Data size: " << Cfg.Sz << std::endl;
  qout << "Histogram size: " << Cfg.HistSz << std::endl;
  qout << "Global size: " << Cfg.GlobSz << std::endl;
  qout << "Local size: " << Cfg.LocSz << std::endl;
  if (Cfg.Vis)
    qout << "Visual mode" << std::endl;
  if (!Cfg.Image.empty() && Cfg.WriteOutput)
    qout << "Histogram images: " << Cfg.OutputPath << std::endl;
  if (Cfg.Detailed)
    qout << "Detailed events" << std::endl;
}

} // namespace hist

template <typename T> class Histogramm {
  sycl::queue DeviceQueue_;

public:
  using type = T;
  Histogramm(sycl::queue &DeviceQueue) : DeviceQueue_(DeviceQueue) {}
  virtual EvtRet_t operator()(const T *Data, T *Bins, int NumData,
                              int NumBins) = 0;
  sycl::queue &Queue() { return DeviceQueue_; }
  const sycl::queue &Queue() const { return DeviceQueue_; }
  virtual ~Histogramm() {}
};

template <typename T> struct HistogrammHost : public Histogramm<T> {
  HistogrammHost(sycl::queue &DeviceQueue) : Histogramm<T>(DeviceQueue) {}
  EvtRet_t operator()(const T *Data, T *Bins, int NumData,
                      int NumBins) override {
    host_reference::histogram(Data, Bins, NumData, NumBins);
    return {}; // nothing to construct as event
  }
};

template <typename T> class HistogrammTester {
  Histogramm<T> &Hist_;
  Timer Timer_;
  const T *Data_;
  int NumData_, NumBins_;
  std::vector<T> Bins_;

public:
  HistogrammTester(Histogramm<T> &Hist, const T *Data, int NumData, int NumBins)
      : Hist_(Hist), Data_(Data), NumData_(NumData), NumBins_(NumBins),
        Bins_(NumBins) {}

  std::pair<unsigned, unsigned long long> calculate(hist::Config Cfg) {
    Timer_.start();
    EvtRet_t Ret = Hist_(Data_, Bins_.data(), NumData_, NumBins_);
    Timer_.stop();
    auto EvtTiming = getTime(Ret, Cfg.Detailed ? false : true);
    return {Timer_.elapsed(), EvtTiming};
  }

  const T *data() const { return Data_; }
  auto dataBins() { return Bins_.data(); }
  auto sizeBins() { return Bins_.size(); }
  auto beginBins() { return Bins_.begin(); }
  auto endBins() { return Bins_.end(); }
};

template <typename T>
void dump_hist(std::ostream &Os, std::string Name, const T *Data, int Sz) {
  Os << Name << ":\n";
  // 16 in a row is convenient if numbers are small
  visualize_seq_break(Data, Data + Sz, 16, Os);
  Os << "\n";
}

template <typename HistChildT, typename Ty>
HistogrammTester<Ty> single_hist_sequence(sycl::queue &Q, hist::Config Cfg,
                                          Ty *Data) {
  std::vector<Ty> HostData;
  if (Cfg.Runtime.MeasureHost || Cfg.Runtime.Verify) {
    qout << "Calculating host" << std::endl;
    HistogrammHost<Ty> HistH{Q}; // Q unused by host implementation
    HistogrammTester<Ty> TesterH{HistH, Data, Cfg.Sz, Cfg.HistSz};
    auto ElapsedH = TesterH.calculate(Cfg);
    if (Cfg.Runtime.MeasureHost)
      qout << "Measured host time: " << ElapsedH.first / msec_per_sec
           << std::endl;
    HostData.assign(TesterH.beginBins(), TesterH.endBins());
    if (Cfg.Vis)
      dump_hist(qout, "Host result", HostData.data(), Cfg.HistSz);
  }

  HistChildT Hist{Q, Cfg};

  HistogrammTester<Ty> Tester{Hist, Data, Cfg.Sz, Cfg.HistSz};

  qout << "Calculating gpu" << std::endl;
  auto Elapsed = Tester.calculate(Cfg);

  auto ExecTime = Elapsed.second / nsec_per_sec;
  qout << "Measured time: " << Elapsed.first / msec_per_sec << std::endl
       << "Pure execution time: " << ExecTime << std::endl;

  // Quiet mode output: size, elapsed time
  if (Cfg.Quiet) {
    qout.set(!Cfg.Quiet);
    qout << Cfg.Sz << " " << ExecTime << "\n";
    qout.set(Cfg.Quiet);
  }

  Ty *GPUData = Tester.dataBins();

  if (Cfg.Vis) {
    dump_hist(qout, "Data: ", Tester.data(), Cfg.Sz);
    dump_hist(qout, "GPU result", GPUData, Cfg.HistSz);
  }

  // verification with host result
  if (Cfg.Runtime.Verify) {
    auto MisPoint =
        std::mismatch(HostData.begin(), HostData.end(), GPUData);
    if (MisPoint.first != HostData.end()) {
      ptrdiff_t I = std::distance(HostData.begin(), MisPoint.first);
      qout << "Mismatch at: " << I << std::endl;
      qout << *MisPoint.first << " vs " << *MisPoint.second << std::endl;
      throw std::runtime_error("Mismatch");
    }
  }
  return Tester;
}

#ifdef CIMG_ENABLE
// implemented in terms of single_hist_sequence
template <typename HistChildT>
void cimg_hist_sequence(sycl::queue &Q, hist::Config Cfg) {
  using Ty = typename HistChildT::type;
  qout << "Initializing with image: " << Cfg.Image << std::endl;
  cimg_library::CImg<unsigned char> Image(Cfg.Image.c_str());
  Cfg.Sz = Image.width() * Image.height();
  qout << "Overriding size with image size " << Cfg.Sz << std::endl;
  // RGB channels
  std::vector<Ty> DataR(Image.data(), Image.data() + Cfg.Sz);
  std::vector<Ty> DataG(Image.data() + Cfg.Sz, Image.data() + 2 * Cfg.Sz);
  std::vector<Ty> DataB(Image.data() + 2 * Cfg.Sz, Image.data() + 3 * Cfg.Sz);
  auto TesterR = single_hist_sequence<HistChildT, Ty>(Q, Cfg, DataR.data());
  auto TesterG = single_hist_sequence<HistChildT, Ty>(Q, Cfg, DataG.data());
  auto TesterB = single_hist_sequence<HistChildT, Ty>(Q, Cfg, DataB.data());

  auto RMaxIt = std::max_element(TesterR.beginBins(), TesterR.endBins());
  auto GMaxIt = std::max_element(TesterG.beginBins(), TesterG.endBins());
  auto BMaxIt = std::max_element(TesterB.beginBins(), TesterB.endBins());
  if (RMaxIt == TesterR.endBins() || GMaxIt == TesterG.endBins() ||
      BMaxIt == TesterB.endBins())
    throw std::runtime_error("Empty bins");

  if (!Cfg.WriteOutput)
    return;

  constexpr int DispHeight = 400;
  const int DispWidth = Cfg.HistSz * Cfg.BWidth;
  auto RImage = drawer::histogram_image(TesterR.dataBins(), TesterR.sizeBins(),
                                        *RMaxIt, DispWidth, DispHeight,
                                        drawer::red);
  auto GImage = drawer::histogram_image(TesterG.dataBins(), TesterG.sizeBins(),
                                        *GMaxIt, DispWidth, DispHeight,
                                        drawer::green);
  auto BImage = drawer::histogram_image(TesterB.dataBins(), TesterB.sizeBins(),
                                        *BMaxIt, DispWidth, DispHeight,
                                        drawer::blue);
  const auto RPath = drawer::suffixed_path(Cfg.OutputPath, "-red");
  const auto GPath = drawer::suffixed_path(Cfg.OutputPath, "-green");
  const auto BPath = drawer::suffixed_path(Cfg.OutputPath, "-blue");
  RImage.save(RPath.c_str());
  GImage.save(GPath.c_str());
  BImage.save(BPath.c_str());
  qout << "Wrote " << RPath << ", " << GPath << ", and " << BPath << "\n";
}
#endif

template <typename HistChildT> void test_sequence(int argc, char **argv) {
  try {
    using Ty = typename HistChildT::type;
    auto Cfg = hist::read_config(argc, argv);
    qout << "Welcome to histogram" << std::endl;
    dump_config_info(Cfg);
    auto Q = set_queue(Cfg.Runtime);
    print_info(qout, Q.get_device());

    if (Cfg.Image.empty()) {
      std::vector<Ty> Data;
      qout << "Initializing with random" << std::endl;
      Data.resize(Cfg.Sz);
      if (Cfg.Zero)
        std::fill(Data.begin(), Data.end(), 0);
      else
        rand_initialize(Data.begin(), Data.end(), 0, Cfg.HistSz - 1);
      single_hist_sequence<HistChildT>(Q, Cfg, Data.data());
    } else {
#ifdef CIMG_ENABLE
      cimg_hist_sequence<HistChildT>(Q, Cfg);
#else
      std::cerr << "Please build with CImg support" << std::endl;
      std::terminate();
#endif // CIMG_ENABLE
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
  qout << "Everything is correct" << std::endl;
}

} // namespace sycltesters

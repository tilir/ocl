//------------------------------------------------------------------------------
//
// Option parsing to use in testing system
//
//------------------------------------------------------------------------------
//
// This file is licensed after LGPL v3
// Look at: https://www.gnu.org/licenses/lgpl-3.0.en.html for details
//
//------------------------------------------------------------------------------

#pragma once

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include <boost/program_options.hpp>

namespace options {

namespace po = boost::program_options;

class Parser final {
  po::options_description desc_{"Available options"};
  po::variables_map vm_;
  bool parsed_ = false;

public:
  Parser() {
    desc_.add_options()("help", "Produce help message");
  }

  template <typename T>
  void add(std::string name, T defval, std::string description = "") {
    assert(!parsed_ && "Please do not add options after they are parsed");
    auto Value = po::value<T>()->default_value(defval)->implicit_value(defval);
    desc_.add_options()(name.c_str(), Value, description.c_str());
  }

  template <typename T> T get(std::string name) const {
    assert(parsed_ && "Please do not query options before they are parsed");
    return vm_[name].as<T>();
  }

  bool exists(const std::string &name) const {
    assert(parsed_ && "Please do not query options before they are parsed");
    const auto It = vm_.find(name);
    if (It == vm_.end())
      throw std::runtime_error("Option not present in list, use add");
    return !It->second.defaulted();
  }

  void parse(int argc, char **argv) {
    assert(!parsed_ && "Please do not try to parse more then once");

    const auto Style = po::command_line_style::default_style |
                       po::command_line_style::allow_long_disguise;
    po::store(po::parse_command_line(argc, argv, desc_, Style), vm_);
    po::notify(vm_);

    parsed_ = true;

    if (vm_.count("help") > 0) {
      std::cout << desc_ << std::endl;
      std::exit(0);
    }
  }

  bool parsed() const noexcept { return parsed_; }
};

} // namespace options

// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include <istream>
#include <ostream>
#include <string>
#include "nekofish/board.hpp"
#include "nekofish/nnue.hpp"
#include "nekofish/search.hpp"

namespace nekofish {
int runUci(std::istream& in, std::ostream& out, const std::string& defaultNetPath);
}  // namespace nekofish

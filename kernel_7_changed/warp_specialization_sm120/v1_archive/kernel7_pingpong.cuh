#pragma once
#include "ws_core.h"
// One producer warp feeds two independent 128-thread consumer groups in order.
// Each group computes a different tile, with two kernel7 microtiles per thread.
using Kernel7PingPong = kernel7_ws::Plan<2,128,false>;

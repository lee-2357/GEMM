#pragma once
#include "ws_core.h"
// Custom hybrid: each lane has two cooperative consumer groups; two lanes
// process different tiles and can overlap epilogue with the other lane's math.
using Kernel7CooperativePingPong = kernel7_ws::Plan<2,256,false>;

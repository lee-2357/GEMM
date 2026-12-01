#pragma once
#include "ws_core.h"
// Same custom hybrid, persistent tasks follow CUTLASS Identity Swizzle<4>.
using Kernel7CooperativePingPongRaster = kernel7_ws::Plan<2,256,true>;

#pragma once
#include "ws_core.h"
// One producer warp, two consumer warp-groups cooperate on halves of one tile.
using Kernel7Cooperative = kernel7_ws::Plan<1,256,false>;

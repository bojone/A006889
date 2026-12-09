#define TWOZEROS_GROUP_FILTER
#define TWOZEROS_WARP_CANDIDATES
#define TWOZEROS_WARP_EMPTY
#define TWOZEROS_DEVICE_TRANSPOSE
#include "twozeros_peer42.cu"
static_assert(GPU_CHUNK == 32, "warp candidates require full-warp chunks");

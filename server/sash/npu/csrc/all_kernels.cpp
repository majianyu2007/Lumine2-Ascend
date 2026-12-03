// Unity translation unit for all Ascend C device kernels so CANN's kernel_operator.h
// (which defines a non-inline g_tilingKey symbol) is instantiated exactly once per fatobj.
#include "gdn_kernels.cpp"
#include "w8a8_kernels.cpp"

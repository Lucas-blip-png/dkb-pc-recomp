#pragma once
#include <stdint.h>

// A copy of module w (n words) whose access chains into a uniform block's array take the array index through
// UMin(index, length - 1) (spirv_ubo_clamp.c). NULL when no chain indexes such an array at a computed index, or when the
// module has a shape the rewrite does not know; the caller then keeps the module as it is. *n_chains: chains clamped.
uint32_t *spirv_ubo_clamp(const uint32_t *w, uint64_t n, uint64_t *out_n, unsigned *n_chains);

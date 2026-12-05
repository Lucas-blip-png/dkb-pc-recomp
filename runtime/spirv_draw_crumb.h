#pragma once
#include <stdint.h>

// A copy of vertex or fragment module w (n words) that raises words of the storage buffer at set 0, binding binding,
// to the draw number in its push constant at the start and at each exit of main (spirv_draw_crumb.c): words 0 and 1 for
// a vertex stage, fs_word and fs_word + 1 for a fragment stage. NULL for another stage or a module shape the rewrite does
// not know; the caller then keeps the module as it is.
// count: a listed fragment stage also counts its invocations (words 48 + 2i and 49 + 2i, spirv_draw_crumb.c).
uint32_t *spirv_draw_crumb(const uint32_t *w, uint64_t n, uint32_t binding, uint32_t fs_word, int count, uint64_t *out_n);

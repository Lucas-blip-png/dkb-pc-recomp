// Uniform-block array indices kept inside the array (gfx_spirv.c gfx_spirv_final, DKB_UBO_CLAMP).
//
// The translator declares each constant bank as a uniform block of one array, vec4 _m0[4096] (64 KiB), and a read at
// an offset the shader computed indexes that array with the computed value. Bananza's skinned meshes read their bone
// palette that way: c4 at bone index * 48 + row, the bone index taken from a vertex input. On Maxwell a constant-bank
// read past the bound size returns 0. Vulkan's robustBufferAccess keeps such a read inside the buffer, but on MoltenVK
// a uniform block is a Metal constant buffer that nothing bounds, so an index past the array reads whatever memory
// follows. With MVK_CONFIG_DEBUG=1 and DKB_VK_LABELS=1, the encoders Metal reported as faulted after the device losses
// on an M4 Max were single draws of skinned vertex stages (a1545efe2f3bcbd3 twice, c21a791a4502271c, 44b05abe64a7518b,
// a4fb4ead3f2ae918), each a GPU hang or an address fault.
//
// The rewrite: every OpAccessChain or OpInBoundsAccessChain whose base is a Uniform variable of a Block struct whose
// member 0 is an array of constant length L, with member index 0 and a computed array index i, takes UMin(i, L - 1)
// (GLSL.std.450) instead of i. UMin compares unsigned, so a negative index also lands on the last element. A clamped
// read returns the array's last element, not Maxwell's 0: it stays inside the 64 KiB the descriptor's range starts.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "spirv_ubo_clamp.h"

enum {
    OP_EXT_INST_IMPORT = 11, OP_EXT_INST = 12, OP_TYPE_INT = 21, OP_TYPE_ARRAY = 28, OP_TYPE_STRUCT = 30,
    OP_TYPE_POINTER = 32, OP_CONSTANT = 43, OP_FUNCTION = 54, OP_VARIABLE = 59, OP_ACCESS_CHAIN = 65,
    OP_IN_BOUNDS_ACCESS_CHAIN = 66, OP_DECORATE = 71, DEC_BLOCK = 2, SC_UNIFORM = 2, GLSL_UMIN = 38,
};

// Opcodes in a function body whose word 1 is not a result type (no result, or a result id alone).
static int no_type(uint32_t op) {
    switch (op) {
    case 248: case 249: case 250: case 251: case 252: case 253: case 254: case 255:   // label, branch, ... unreachable
    case 62: case 63: case 64:                                                         // store, copy memory
    case 8: case 317: case 224: case 225: case 218: case 219: case 220: case 228:      // line, no line, barriers, atomics
    case 246: case 247: case 56: case 54: case 55: case 99:                            // merges, function end, image write
        return 1;
    }
    return 0;
}

uint32_t *spirv_ubo_clamp(const uint32_t *w, uint64_t n, uint64_t *out_n, unsigned *n_chains) {
    *n_chains = 0;
    if (n < 5 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 22)) return NULL;
    uint32_t bound = w[3], glsl = 0;
    // per id: what it is (1 int type, 2 32-bit constant, 3 array, 4 Block struct, 5 Uniform pointer, 6 Uniform
    // variable), a, b: int type (width | signed << 8) / constant (type, value) / array (length id) / struct member 0 /
    // pointer pointee / variable pointer type; vtype: result type of a value in a function body.
    uint8_t *kind = calloc(bound, 1);
    uint32_t *a = calloc(bound, sizeof *a), *b = calloc(bound, sizeof *b), *vtype = calloc(bound, sizeof *vtype);
    uint32_t *res = NULL;
    uint64_t first_fn = 0;
    if (!kind || !a || !b || !vtype) goto done;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        if (!wc || i + wc > n) goto done;
        const uint32_t *x = w + i;
        if (op == OP_EXT_INST_IMPORT && wc >= 3 && !strncmp((const char *)&x[2], "GLSL.std.450", 4 * (wc - 2))) glsl = x[1];
        else if (op == OP_TYPE_INT && wc == 4 && x[1] < bound) kind[x[1]] = 1, a[x[1]] = x[2] | x[3] << 8;
        else if (op == OP_CONSTANT && wc == 4 && x[2] < bound) kind[x[2]] = 2, a[x[2]] = x[1], b[x[2]] = x[3];
        else if (op == OP_TYPE_ARRAY && wc == 4 && x[1] < bound) kind[x[1]] = 3, a[x[1]] = x[3];
        else if (op == OP_TYPE_STRUCT && wc >= 3 && x[1] < bound) b[x[1]] = x[2];   // Block decoration comes first
        else if (op == OP_DECORATE && wc >= 3 && x[2] == DEC_BLOCK && x[1] < bound) kind[x[1]] = 4;
        else if (op == OP_TYPE_POINTER && wc == 4 && x[1] < bound && x[2] == SC_UNIFORM) kind[x[1]] = 5, a[x[1]] = x[3];
        else if (op == OP_VARIABLE && wc >= 4 && x[2] < bound && x[3] == SC_UNIFORM) kind[x[2]] = 6, a[x[2]] = x[1];
        if (op == OP_FUNCTION && !first_fn) first_fn = i;
        if (first_fn && wc >= 3 && !no_type(op) && x[2] < bound) vtype[x[2]] = x[1];
        i += wc;
    }
    if (!glsl || !first_fn) goto done;
    // The array length behind a chain's base, or 0 when the chain is not one the rewrite clamps.
#define CHAIN_LEN(x, wc)                                                                                                \
    ((wc) >= 6 && (x)[3] < bound && kind[(x)[3]] == 6 && kind[a[(x)[3]]] == 5 && a[a[(x)[3]]] < bound &&                 \
             kind[a[a[(x)[3]]]] == 4 && b[a[a[(x)[3]]]] < bound && kind[b[a[a[(x)[3]]]]] == 3 && (x)[4] < bound &&        \
             kind[(x)[4]] == 2 && !b[(x)[4]] && (x)[5] < bound && kind[(x)[5]] != 2 && vtype[(x)[5]] < bound &&           \
             kind[vtype[(x)[5]]] == 1 && (a[vtype[(x)[5]]] & 0xff) == 32 && a[b[a[a[(x)[3]]]]] < bound &&                 \
             kind[a[b[a[a[(x)[3]]]]]] == 2                                                                              \
         ? b[a[b[a[a[(x)[3]]]]]]                                                                                         \
         : 0)
    // The constants L - 1 the chains need, one per (index type, length): at most a few distinct pairs.
    enum { PAIRS = 16 };
    struct { uint32_t type, len, id; } pair[PAIRS];
    int np = 0;
    unsigned chains = 0;
    for (uint64_t i = first_fn; i < n;) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        const uint32_t *x = w + i;
        uint32_t len = (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) ? CHAIN_LEN(x, wc) : 0;
        if (len) {
            uint32_t t = vtype[x[5]];
            int k = 0;
            while (k < np && (pair[k].type != t || pair[k].len != len)) k++;
            if (k == np) {
                if (np == PAIRS) goto done;
                pair[np++] = (typeof(pair[0])){t, len, bound++};
            }
            chains++;
        }
        i += wc;
    }
    if (!chains) goto done;
    uint64_t on = n + 4ull * np + 7ull * chains;
    res = malloc(on * sizeof *res);
    if (!res) goto done;
    memcpy(res, w, first_fn * sizeof *res);
    uint64_t o = first_fn;
    for (int k = 0; k < np; k++)   // before the first function: after every type, as the constants may be
        res[o++] = 4u << 16 | OP_CONSTANT, res[o++] = pair[k].type, res[o++] = pair[k].id, res[o++] = pair[k].len - 1;
    for (uint64_t i = first_fn; i < n;) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        const uint32_t *x = w + i;
        uint32_t len = (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) ? CHAIN_LEN(x, wc) : 0;
        if (len) {
            uint32_t t = vtype[x[5]], c = 0, id = bound++;
            for (int k = 0; k < np; k++)
                if (pair[k].type == t && pair[k].len == len) c = pair[k].id;
            res[o++] = 7u << 16 | OP_EXT_INST, res[o++] = t, res[o++] = id, res[o++] = glsl, res[o++] = GLSL_UMIN;
            res[o++] = x[5], res[o++] = c;
            memcpy(res + o, x, wc * sizeof *res);
            res[o + 5] = id;
            o += wc;
        } else {
            memcpy(res + o, x, wc * sizeof *res);
            o += wc;
        }
        i += wc;
    }
#undef CHAIN_LEN
    res[3] = bound;
    *out_n = o;
    *n_chains = chains;
done:
    free(kind), free(a), free(b), free(vtype);
    if (res && !*n_chains) free(res), res = NULL;
    return res;
}

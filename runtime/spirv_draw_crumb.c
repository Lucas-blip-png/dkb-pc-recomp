// Draw breadcrumbs inside a render pass (DKB_DRAW_CRUMBS=1, diagnostic; vk_pipeline.c make_module_linked).
//
// A device loss on MoltenVK names the Metal encoder that hung (DKB_VK_LABELS=1 with MVK_CONFIG_DEBUG=1), and an
// encoder holds a whole render pass. To name the draw inside it, every vertex and fragment stage records how far the
// GPU got: each draw pushes its number as a 4-byte push constant (vk_exec_draw.c draw_crumb), and the rewritten stage
// raises a word of a host-coherent storage buffer to that number, once at the start of main and once before each
// return or kill. After the loss the report (vk_crumbs.c draw_crumb_report) reads the words back: the highest draw
// whose vertex or fragment work started and the highest whose work finished, for each stage.
//
// The rewrite: a storage buffer variable { uint w[8] } at set 0, binding VK_DRAW_CRUMB_BINDING, and a push constant
// block { uint seq }. The entry block of main gets a new label and ends in a selection: when the start word is below
// seq, an OpAtomicUMax raises it; the rest of the original entry block follows under the original label, so OpPhi
// operands naming it stay right (nothing branches to an entry block, so its own label is free to change). Each
// OpReturn, OpKill or OpTerminateInvocation of main gets the same selection on the end word in front of it. The load
// before the atomic keeps most invocations of a draw from contending on one word. Word 0 and 1: vertex start and end;
// fs_word and fs_word + 1: fragment start and end (2 for every fragment stage, 16 + 2i for the i-th listed origin of
// DKB_DRAW_CRUMBS=vs,fs=..., so each listed stage has words of its own).
//
// The bounds probe: Metal bounds no storage buffer read, so an index past the bound range reads whatever follows and
// faults when that memory is not mapped. Behind every OpAccessChain or OpInBoundsAccessChain into a storage buffer
// variable whose block holds one runtime array (the translator's uint _m0[]), the invocation compares the element index
// with OpArrayLength and keeps, in two Private words, the highest index + 1 that was past the length and the length it
// was compared with. The read itself is left as it was. Before each exit of main, an invocation that kept one raises
// words 8..11 (vertex) or 12..15 (fragment): the newest draw number with such a read, the highest index + 1, the length
// at that index (stored, so the newest), and a count of invocations.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "spirv_draw_crumb.h"

enum {
    OP_NAME = 5, OP_ENTRY_POINT = 15, OP_TYPE_BOOL = 20, OP_TYPE_INT = 21, OP_TYPE_ARRAY = 28, OP_TYPE_STRUCT = 30,
    OP_TYPE_POINTER = 32, OP_CONSTANT = 43, OP_FUNCTION = 54, OP_FUNCTION_END = 56, OP_VARIABLE = 59, OP_LOAD = 61,
    OP_ACCESS_CHAIN = 65, OP_IN_BOUNDS_ACCESS_CHAIN = 66, OP_ARRAY_LENGTH = 68, OP_DECORATE = 71, OP_STORE = 62,
    OP_TYPE_RUNTIME_ARRAY = 29, OP_IADD = 128, OP_UGREATER_THAN = 172, OP_UGREATER_THAN_EQUAL = 174, OP_SELECT = 169,
    OP_ATOMIC_EXCHANGE = 229, OP_ATOMIC_IADD = 234, OP_MEMBER_DECORATE = 72, OP_ULESS_THAN = 176, OP_ATOMIC_UMAX = 239,
    OP_SELECTION_MERGE = 247, OP_LABEL = 248, OP_BRANCH = 249, OP_BRANCH_CONDITIONAL = 250, OP_KILL = 252,
    OP_RETURN = 253, OP_LINE = 8, OP_NO_LINE = 317, OP_TERMINATE_INVOCATION = 4416,
    DEC_BLOCK = 2, DEC_BUFFER_BLOCK = 3, DEC_ARRAY_STRIDE = 6, DEC_OFFSET = 35, DEC_BINDING = 33, DEC_SET = 34,
    SC_UNIFORM = 2, SC_PRIVATE = 6, SC_PUSH_CONSTANT = 9, SC_STORAGE_BUFFER = 12, EXEC_VERTEX = 0, EXEC_FRAGMENT = 4,
};

static uint64_t emit(uint32_t *o, uint64_t at, uint32_t op, int n, const uint32_t *a) {
    o[at++] = (uint32_t)(n + 1) << 16 | op;
    for (int i = 0; i < n; i++) o[at++] = a[i];
    return at;
}
#define E(op, ...) (o = emit(r, o, op, (int)(sizeof((uint32_t[]){__VA_ARGS__}) / 4), (uint32_t[]){__VA_ARGS__}))

uint32_t *spirv_draw_crumb(const uint32_t *w, uint64_t n, uint32_t binding, uint32_t fs_word, int count, uint64_t *out_n) {
    if (n < 5 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 22)) return NULL;
    uint32_t version = w[1], bound = w[3], main = 0, model = ~0u, t_uint = 0, t_bool = 0, n_entry = 0;
    uint64_t entry = 0, first_type = 0, first_fn = 0;
    // Per id: 1 runtime array, 2 Block or BufferBlock decorated, 4 struct of one runtime array, 8 pointer to a storage
    // buffer struct of one runtime array, 16 such a variable (the bounds probe's buffers).
    uint32_t kind_n = bound;
    uint8_t *kind = calloc(bound, 1);
    if (!kind) return NULL;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        if (!wc || i + wc > n) { free(kind); return NULL; }
        const uint32_t *x = w + i;
        if (op == OP_TYPE_RUNTIME_ARRAY && wc == 3 && x[1] < bound) kind[x[1]] |= 1;
        else if (op == OP_DECORATE && wc >= 3 && x[1] < bound && (x[2] == DEC_BLOCK || x[2] == DEC_BUFFER_BLOCK))
            kind[x[1]] |= 2;
        else if (op == OP_TYPE_STRUCT && wc == 3 && x[1] < bound && x[2] < bound && (kind[x[2]] & 1)) kind[x[1]] |= 4;
        else if (op == OP_TYPE_POINTER && wc == 4 && x[1] < bound && x[3] < bound && (kind[x[3]] & 6) == 6 &&
                 (x[2] == SC_STORAGE_BUFFER || x[2] == SC_UNIFORM))
            kind[x[1]] |= 8;   // a Uniform BufferBlock before 1.3; a Uniform Block of a runtime array is not valid
        else if (op == OP_VARIABLE && wc >= 4 && x[1] < bound && x[2] < bound && (kind[x[1]] & 8)) kind[x[2]] |= 16;
        if (op == OP_ENTRY_POINT && wc >= 4) model = x[1], main = x[2], entry = i, n_entry++;
        else if (op == OP_TYPE_INT && wc == 4 && x[2] == 32 && !x[3]) t_uint = x[1];
        else if (op == OP_TYPE_BOOL && wc == 2) t_bool = x[1];
        if (!first_type && op >= 19 && op <= 39) first_type = i;
        if (op == OP_FUNCTION && !first_fn) first_fn = i;
        i += wc;
    }
    if (n_entry != 1 || (model != EXEC_VERTEX && model != EXEC_FRAGMENT) || !first_type || !first_fn) { free(kind); return NULL; }
    uint64_t probes = 0;
    for (uint64_t i = first_fn; i < n; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && wc >= 6 && w[i + 3] < bound && (kind[w[i + 3]] & 16))
            probes++;
    }
    uint32_t slot = model == EXEC_VERTEX ? 0 : fs_word, probe = model == EXEC_VERTEX ? 8 : 12;
    if (slot + 1 >= 48) { free(kind); return NULL; }
    // A listed fragment stage (fs_word 16 + 2i) also counts its invocations: word 48 + 2i is raised by one at the start
    // of main, 49 + 2i before each exit, so after a loss their difference is the number still running (or stopped
    // inside the stage). Helper invocations do not count: their atomics have no effect.
    int counted = count && model != EXEC_VERTEX && slot >= 16;
    uint32_t cnt = counted ? 48 + (slot - 16) : 0;
    int ssbo = version >= 0x10400;   // 1.4 on: StorageBuffer (core since 1.3) and every global in the interface list
    uint32_t sc = ssbo ? SC_STORAGE_BUFFER : SC_UNIFORM;
    // New ids.
    int new_uint = !t_uint, new_bool = !t_bool;
    if (new_uint) t_uint = bound++;
    if (new_bool) t_bool = bound++;
    uint32_t c0 = bound++, c1 = bound++, c8 = bound++, c_ob = bound++, c_ob1 = bound++, c_ob2 = bound++, c_ob3 = bound++,
             p_priv = bound++, v_oidx = bound++, v_olen = bound++, c_start = bound++, c_end = bound++, t_arr = bound++,
             t_buf = bound++, p_buf = bound++, v_buf = bound++, p_u = bound++, t_pc = bound++, p_pc = bound++,
             v_pc = bound++, p_pcu = bound++, entry_label = bound++, a_seq = bound++, seq = bound++, a_start = bound++,
             a_end = bound++, c_cnt0 = bound++, c_cnt1 = bound++, a_cnt0 = bound++, a_cnt1 = bound++;
    // Room: the declarations (about 125 words), the entry block's selection (52), about 100 words per exit and 48 per
    // probed chain; checked at the end.
    uint64_t exits = 0;
    for (uint64_t i = first_fn, in_main = 0; i < n; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffffu;
        if (op == OP_FUNCTION) in_main = w[i + 2] == main;
        else if (in_main && (op == OP_RETURN || op == OP_KILL || op == OP_TERMINATE_INVOCATION)) exits++;
    }
    uint32_t *r = malloc((n + 200) * sizeof *r);
    if (!r) { free(kind); return NULL; }
    memcpy(r, w, 5 * sizeof *r);
    uint64_t o = 5;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        const uint32_t *x = w + i;
        if (i == first_type) {   // the annotations end here: the decorations, then the types, before the first type
            E(OP_DECORATE, t_arr, DEC_ARRAY_STRIDE, 4);
            E(OP_DECORATE, t_buf, ssbo ? DEC_BLOCK : DEC_BUFFER_BLOCK);
            E(OP_MEMBER_DECORATE, t_buf, 0, DEC_OFFSET, 0);
            E(OP_DECORATE, v_buf, DEC_SET, 0);
            E(OP_DECORATE, v_buf, DEC_BINDING, binding);
            E(OP_DECORATE, t_pc, DEC_BLOCK);
            E(OP_MEMBER_DECORATE, t_pc, 0, DEC_OFFSET, 0);
        }
        if (i == first_fn) {   // after every type and global: the new types, constants and variables
            if (new_uint) E(OP_TYPE_INT, t_uint, 32, 0);
            if (new_bool) E(OP_TYPE_BOOL, t_bool);
            E(OP_CONSTANT, t_uint, c0, 0);
            E(OP_CONSTANT, t_uint, c1, 1);
            E(OP_CONSTANT, t_uint, c8, 96);   // the buffer's words (vk_crumbs.c DC_BYTES)
            E(OP_CONSTANT, t_uint, c_ob, probe);
            E(OP_CONSTANT, t_uint, c_ob1, probe + 1);
            E(OP_CONSTANT, t_uint, c_ob2, probe + 2);
            E(OP_CONSTANT, t_uint, c_ob3, probe + 3);
            E(OP_TYPE_POINTER, p_priv, SC_PRIVATE, t_uint);
            E(OP_VARIABLE, p_priv, v_oidx, SC_PRIVATE, c0);
            E(OP_VARIABLE, p_priv, v_olen, SC_PRIVATE, c0);
            E(OP_CONSTANT, t_uint, c_start, slot);
            E(OP_CONSTANT, t_uint, c_end, slot + 1);
            E(OP_CONSTANT, t_uint, c_cnt0, cnt);
            E(OP_CONSTANT, t_uint, c_cnt1, cnt + 1);
            E(OP_TYPE_ARRAY, t_arr, t_uint, c8);
            E(OP_TYPE_STRUCT, t_buf, t_arr);
            E(OP_TYPE_POINTER, p_buf, sc, t_buf);
            E(OP_VARIABLE, p_buf, v_buf, sc);
            E(OP_TYPE_POINTER, p_u, sc, t_uint);
            E(OP_TYPE_STRUCT, t_pc, t_uint);
            E(OP_TYPE_POINTER, p_pc, SC_PUSH_CONSTANT, t_pc);
            E(OP_VARIABLE, p_pc, v_pc, SC_PUSH_CONSTANT);
            E(OP_TYPE_POINTER, p_pcu, SC_PUSH_CONSTANT, t_uint);
        }
        if (i == entry && ssbo) {   // the entry point with the four variables added to its interface
            r[o] = (wc + 4) << 16 | op;
            memcpy(r + o + 1, x + 1, (wc - 1) * sizeof *r);
            r[o + wc] = v_buf, r[o + wc + 1] = v_pc, r[o + wc + 2] = v_oidx, r[o + wc + 3] = v_olen;
            o += wc + 4;
            i += wc;
            continue;
        }
        memcpy(r + o, x, wc * sizeof *r);
        o += wc;
        i += wc;
    }
    // Second pass over the copy's function section, now that the declarations are in: rewrite main.
    uint64_t m = o;
    uint32_t *f = r;
    uint64_t cap = m + 80 + 128 * exits + 64 * probes;
    r = malloc(cap * sizeof *r);
    if (!r) { free(f); free(kind); return NULL; }
    memcpy(r, f, 5 * sizeof *r);   // the header
    o = 5;
    int in_main = 0, entry_open = 0, entry_done = 0;
    for (uint64_t i = 5; i < m;) {
        uint32_t op = f[i] & 0xffffu, wc = f[i] >> 16;
        const uint32_t *x = f + i;
        if (op == OP_FUNCTION) in_main = x[2] == main;
        if (in_main && !entry_done && op == OP_LABEL && !entry_open) {   // the entry block, under a new label
            E(OP_LABEL, entry_label);
            entry_open = 1;
            uint32_t orig = x[1];
            i += wc;
            while (i < m && ((f[i] & 0xffffu) == OP_VARIABLE || (f[i] & 0xffffu) == OP_LINE || (f[i] & 0xffffu) == OP_NO_LINE)) {
                memcpy(r + o, f + i, (f[i] >> 16) * sizeof *r);
                o += f[i] >> 16, i += f[i] >> 16;
            }
            uint32_t cur = bound++, lt = bound++, a = bound++, um = bound++;
            E(OP_ACCESS_CHAIN, p_pcu, a_seq, v_pc, c0);
            E(OP_LOAD, t_uint, seq, a_seq);
            E(OP_ACCESS_CHAIN, p_u, a_start, v_buf, c0, c_start);
            E(OP_ACCESS_CHAIN, p_u, a_end, v_buf, c0, c_end);
            if (counted) {
                E(OP_ACCESS_CHAIN, p_u, a_cnt0, v_buf, c0, c_cnt0);
                E(OP_ACCESS_CHAIN, p_u, a_cnt1, v_buf, c0, c_cnt1);
                E(OP_ATOMIC_IADD, t_uint, bound++, a_cnt0, c1, c0, c1);
            }
            E(OP_LOAD, t_uint, cur, a_start);
            E(OP_ULESS_THAN, t_bool, lt, cur, seq);
            E(OP_SELECTION_MERGE, orig, 0);
            E(OP_BRANCH_CONDITIONAL, lt, a, orig);
            E(OP_LABEL, a);
            E(OP_ATOMIC_UMAX, t_uint, um, a_start, c1, c0, seq);
            E(OP_BRANCH, orig);
            E(OP_LABEL, orig);
            entry_done = 1;
            continue;
        }
        if (in_main && entry_done && (op == OP_RETURN || op == OP_KILL || op == OP_TERMINATE_INVOCATION)) {
            uint32_t cur = bound++, lt = bound++, a = bound++, mg = bound++, um = bound++;
            if (counted) E(OP_ATOMIC_IADD, t_uint, bound++, a_cnt1, c1, c0, c1);
            E(OP_LOAD, t_uint, cur, a_end);
            E(OP_ULESS_THAN, t_bool, lt, cur, seq);
            E(OP_SELECTION_MERGE, mg, 0);
            E(OP_BRANCH_CONDITIONAL, lt, a, mg);
            E(OP_LABEL, a);
            E(OP_ATOMIC_UMAX, t_uint, um, a_end, c1, c0, seq);
            E(OP_BRANCH, mg);
            E(OP_LABEL, mg);
            // The bounds probe's words, when this invocation read past a storage buffer's length.
            uint32_t oi = bound++, ol = bound++, nz = bound++, b = bound++, mg2 = bound++, a0 = bound++, a1 = bound++,
                     a2 = bound++, a3 = bound++, u0 = bound++, u1 = bound++, u3 = bound++;
            E(OP_LOAD, t_uint, oi, v_oidx);
            E(OP_UGREATER_THAN, t_bool, nz, oi, c0);
            E(OP_SELECTION_MERGE, mg2, 0);
            E(OP_BRANCH_CONDITIONAL, nz, b, mg2);
            E(OP_LABEL, b);
            E(OP_LOAD, t_uint, ol, v_olen);
            E(OP_ACCESS_CHAIN, p_u, a0, v_buf, c0, c_ob);
            E(OP_ACCESS_CHAIN, p_u, a1, v_buf, c0, c_ob1);
            E(OP_ACCESS_CHAIN, p_u, a2, v_buf, c0, c_ob2);
            E(OP_ACCESS_CHAIN, p_u, a3, v_buf, c0, c_ob3);
            E(OP_ATOMIC_UMAX, t_uint, u0, a0, c1, c0, seq);
            E(OP_ATOMIC_UMAX, t_uint, u1, a1, c1, c0, oi);
            E(OP_ATOMIC_EXCHANGE, t_uint, bound++, a2, c1, c0, ol);
            E(OP_ATOMIC_IADD, t_uint, u3, a3, c1, c0, c1);
            E(OP_BRANCH, mg2);
            E(OP_LABEL, mg2);
        }
        if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && wc >= 6 && x[3] < kind_n && (kind[x[3]] & 16)) {
            // The chain as it was, then: past = index >= length; keep index + 1 and the length when it beats the kept.
            memcpy(r + o, x, wc * sizeof *r);
            o += wc, i += wc;
            uint32_t len = bound++, past = bound++, ip1 = bound++, v = bound++, old = bound++, gt = bound++, nw = bound++,
                     oldl = bound++, nl = bound++;
            E(OP_ARRAY_LENGTH, t_uint, len, x[3], 0);
            E(OP_UGREATER_THAN_EQUAL, t_bool, past, x[5], len);
            E(OP_IADD, t_uint, ip1, x[5], c1);
            E(OP_SELECT, t_uint, v, past, ip1, c0);
            E(OP_LOAD, t_uint, old, v_oidx);
            E(OP_UGREATER_THAN, t_bool, gt, v, old);
            E(OP_SELECT, t_uint, nw, gt, v, old);
            E(OP_STORE, v_oidx, nw);
            E(OP_LOAD, t_uint, oldl, v_olen);
            E(OP_SELECT, t_uint, nl, gt, len, oldl);
            E(OP_STORE, v_olen, nl);
            continue;
        }
        memcpy(r + o, x, wc * sizeof *r);
        o += wc;
        i += wc;
    }
    free(f);
    free(kind);
    if (o > cap) abort();   // the room above was miscounted: memory past the copy is already overwritten
    if (!entry_done) { free(r); return NULL; }
    r[3] = bound;
    *out_n = o;
    return r;
}
#undef E

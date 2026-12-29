// Adapted from LAS Recomp runtime/simd_fp.h @ da35b83 (MIT, Copyright (c) 2026 Peiikai).
// FP helpers for one precision; included twice by simd.h (F = s/float, d/double). No include guard.
// Scalar entry points take/return T, vector ones VT (all lanes; callers zero the unused half for Q=0).

#define FN(x) SIMD_CAT(x, F)
#define SGN ((U)1 << (NB - 1))
#define EXPM ((((U)1 << EB) - 1) << MB)
#define QB ((U)1 << (MB - 1))
#define DNAN (EXPM | QB)
#define MINN ((U)1 << MB) // smallest normal
#define VK(v) ((VT){} + (T)(v))
#define K(v) ((T)(v))

SI U FN(fb)(T x) { U u; memcpy(&u, &x, sizeof u); return u; }
SI T FN(fv)(U u) { T x; memcpy(&x, &u, sizeof x); return x; }
SI int FN(isnan)(U u) { return (u & ~SGN) > EXPM; }
SI int FN(issnan)(U u) { return FN(isnan)(u) && !(u & QB); }
SI int FN(isqnan)(U u) { return FN(isnan)(u) && (u & QB); }
SI int FN(isinf)(U u) { return (u & ~SGN) == EXPM; }
SI int FN(iszero)(U u) { return !(u & ~SGN); }
SI int FN(isden)(U u) { return !(u & EXPM) && (u & ~SGN); }
// The asm hides the float origin of u: LLVM turns the bit test into an FP class compare otherwise, and with
// MXCSR.DAZ set (FPCR.FZ) the host compare sees a denormal as zero. Same in FN(vflush).
SI T FN(flush)(T x) {
    U u = FN(fb)(x);
    __asm__("" : "+r"(u));
    return FN(fv)(FN(isden)(u) ? u & SGN : u);
}
// FPCR.FZ input flush for helpers that run host FP.
SI T FN(fz)(Cpu *c, T x) { return c->fpcr & FPCR_FZ ? FN(flush)(x) : x; }
SI T FN(neg)(T x) { return FN(fv)(FN(fb)(x) ^ SGN); }

// FPProcessNaN(s): first signalling NaN (quietened), else first quiet NaN, else (invalid op) default NaN
SN T FN(nan1)(uint64_t fpcr, T a) {
    U x = FN(fb)(a);
    if (!(fpcr & FPCR_DN) && FN(isnan)(x)) return FN(fv)(x | QB);
    return FN(fv)(DNAN);
}
SN T FN(nan2)(uint64_t fpcr, T a, T b) {
    U x = FN(fb)(a), y = FN(fb)(b);
    if (!(fpcr & FPCR_DN)) {
        if (FN(issnan)(x)) return FN(fv)(x | QB);
        if (FN(issnan)(y)) return FN(fv)(y | QB);
        if (FN(isnan)(x)) return a;
        if (FN(isnan)(y)) return b;
    }
    return FN(fv)(DNAN);
}
SN T FN(nan3)(uint64_t fpcr, T a, T b, T d) {
    U x = FN(fb)(a), y = FN(fb)(b), z = FN(fb)(d);
    if (!(fpcr & FPCR_DN)) {
        if (FN(issnan)(x)) return FN(fv)(x | QB);
        if (FN(issnan)(y)) return FN(fv)(y | QB);
        if (FN(issnan)(z)) return FN(fv)(z | QB);
        if (FN(isnan)(x)) return a;
        if (FN(isnan)(y)) return b;
        if (FN(isnan)(z)) return d;
    }
    return FN(fv)(DNAN);
}

// Elementwise FP primitives: Clang uses __builtin_elementwise_* / __builtin_reduce_* directly; GCC falls back to
// exact scalar/x86 intrinsics so both compilers build cleanly with identical semantics.
#if defined(__clang__)
SI T FN(sabs)(T x) { return __builtin_elementwise_abs(x); }
SI VT FN(vabs)(VT x) { return __builtin_elementwise_abs(x); }
SI T FN(sfma)(T a, T b, T c) { return __builtin_elementwise_fma(a, b, c); }
SI VT FN(vfma)(VT a, VT b, VT c) { return __builtin_elementwise_fma(a, b, c); }
SI T FN(ssqrt)(T x) { return __builtin_elementwise_sqrt(x); }
SI VT FN(vsqrt)(VT x) { return __builtin_elementwise_sqrt(x); }
SI T FN(srint)(T x) { return __builtin_elementwise_rint(x); }
SI VT FN(vrint)(VT x) { return __builtin_elementwise_rint(x); }
SI T FN(sceil)(T x) { return __builtin_elementwise_ceil(x); }
SI VT FN(vceil)(VT x) { return __builtin_elementwise_ceil(x); }
SI T FN(sfloor)(T x) { return __builtin_elementwise_floor(x); }
SI VT FN(vfloor)(VT x) { return __builtin_elementwise_floor(x); }
SI T FN(strunc)(T x) { return __builtin_elementwise_trunc(x); }
SI VT FN(vtrunc)(VT x) { return __builtin_elementwise_trunc(x); }
SI T FN(sround)(T x) { return __builtin_elementwise_round(x); }
SI VT FN(vround)(VT x) { return __builtin_elementwise_round(x); }
#define FN_VRED_OR(m) __builtin_reduce_or(m)
#define FN_VRED_AND(m) __builtin_reduce_and(m)
#else
#if NB == 32
SI T FN(sabs)(T x) { return __builtin_fabsf(x); }
SI T FN(sfma)(T a, T b, T c) { return fmaf(a, b, c); }
SI T FN(ssqrt)(T x) { return sqrtf(x); }
SI T FN(srint)(T x) { return rintf(x); }
SI T FN(sceil)(T x) { return ceilf(x); }
SI T FN(sfloor)(T x) { return floorf(x); }
SI T FN(strunc)(T x) { return truncf(x); }
SI T FN(sround)(T x) { return roundf(x); }
#else
SI T FN(sabs)(T x) { return __builtin_fabs(x); }
SI T FN(sfma)(T a, T b, T c) { return fma(a, b, c); }
SI T FN(ssqrt)(T x) { return sqrt(x); }
SI T FN(srint)(T x) { return rint(x); }
SI T FN(sceil)(T x) { return ceil(x); }
SI T FN(sfloor)(T x) { return floor(x); }
SI T FN(strunc)(T x) { return trunc(x); }
SI T FN(sround)(T x) { return round(x); }
#endif
SI VT FN(vabs)(VT x) { return (VT)((VTU)x & ~((VTU){} + SGN)); }
SI VT FN(vfma)(VT a, VT b, VT c) {
#if defined(__FMA__)
#if NB == 32
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_fmadd_pd(a, b, c);
#endif
#else
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(sfma)(a[i], b[i], c[i]);
    return r;
#endif
}
SI VT FN(vsqrt)(VT x) {
#if defined(__x86_64__) || defined(_M_X64)
#if NB == 32
    return _mm_sqrt_ps(x);
#else
    return _mm_sqrt_pd(x);
#endif
#else
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(ssqrt)(x[i]);
    return r;
#endif
}
SI VT FN(vrint)(VT x) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_1__)
#if NB == 32
    return _mm_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    return _mm_round_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#endif
#else
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(srint)(x[i]);
    return r;
#endif
}
SI VT FN(vceil)(VT x) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_1__)
#if NB == 32
    return _mm_round_ps(x, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
#else
    return _mm_round_pd(x, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
#endif
#else
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(sceil)(x[i]);
    return r;
#endif
}
SI VT FN(vfloor)(VT x) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_1__)
#if NB == 32
    return _mm_round_ps(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
#else
    return _mm_round_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
#endif
#else
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(sfloor)(x[i]);
    return r;
#endif
}
SI VT FN(vtrunc)(VT x) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_1__)
#if NB == 32
    return _mm_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
#else
    return _mm_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
#endif
#else
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(strunc)(x[i]);
    return r;
#endif
}
SI VT FN(vround)(VT x) {
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(sround)(x[i]);
    return r;
}
SI int FN(vred_or)(VTS m) {
    int64_t r = 0;
    for (int i = 0; i < NL; i++) r |= m[i];
    return r != 0;
}
SI int FN(vred_and)(VTS m) {
    int64_t r = -1;
    for (int i = 0; i < NL; i++) r &= m[i];
    return r != 0;
}
#define FN_VRED_OR(m) FN(vred_or)(m)
#define FN_VRED_AND(m) FN(vred_and)(m)
#endif

// The arithmetic itself, for scalars and vectors. MADD: a + b*d (a = addend).
// RECPS/RSQRTS get their first operand already negated (FPNeg happens before NaN processing).
SI T FN(scalc)(int op, T a, T b, T d) {
    switch (op) {
    case FOP_ADD:    return a + b;
    case FOP_SUB:    return a - b;
    case FOP_MUL:
    case FOP_MULX:   return a * b;
    case FOP_NMUL:   return -(a * b);
    case FOP_DIV:    return a / b;
    case FOP_ABD:    return FN(sabs)(a - b);
    case FOP_SQRT:   return FN(ssqrt)(a);
    case FOP_MADD:   return FN(sfma)(b, d, a);
    case FOP_RECPS:  return FN(sfma)(a, b, K(2));
    case FOP_RSQRTS: return FN(sfma)(a, b, K(3)) * K(0.5);
    default:         return a;
    }
}
SI VT FN(vcalc)(int op, VT a, VT b, VT d) {
    switch (op) {
    case FOP_ADD:    return a + b;
    case FOP_SUB:    return a - b;
    case FOP_MUL:
    case FOP_MULX:   return a * b;
    case FOP_NMUL:   return -(a * b);
    case FOP_DIV:    return a / b;
    case FOP_ABD:    return FN(vabs)(a - b);
    case FOP_SQRT:   return FN(vsqrt)(a);
    case FOP_MADD:   return FN(vfma)(b, d, a);
    case FOP_RECPS:  return FN(vfma)(a, b, VK(2));
    case FOP_RSQRTS: return FN(vfma)(a, b, VK(3)) * VK(0.5);
    default:         return a;
    }
}

// Lanes whose fast result needs fixing: NaN results (NaN operand or invalid op), RSQRTS overflow. The fast RSQRTS
// rounds 3 + a*b before halving it: an overflow there gives inf when rounding to nearest, but the largest normal
// when rounding toward zero or away from the overflow, which halved is a wrong finite result. AArch64 runs the fast
// path under the guest's rounding mode (the host FPCR is the guest's), so every lane at or above half the largest
// binade's start (exponent field emax - 1, which takes in +-MAX/2 and inf) is redone with the halve-first rsqrts.
#define FRSQ_BIG FN(fv)((U)((1u << EB) - 3) << MB)
#define FBAD(op, r, PFX) ((op) == FOP_RSQRTS ? ((r) != (r)) | (FN(PFX##abs)(r) >= FRSQ_BIG) : (r) != (r))

// (3 + a*b) / 2 with one rounding (a already negated): halve a normal operand first, so a product beyond
// the format's range (which the fast path rounds to inf, or to the largest normal when rounding down) is exact.
SN T FN(rsqrts)(T a, T b) {
    if (FN(sabs)(a) >= FN(fv)(2 * MINN)) return FN(sfma)(a * K(0.5), b, K(1.5));
    if (FN(sabs)(b) >= FN(fv)(2 * MINN)) return FN(sfma)(a, b * K(0.5), K(1.5));
    return FN(sfma)(a, b, K(3)) * K(0.5);
}

// ARM result for a lane flagged by FBAD (operands already flushed).
SN T FN(fix)(uint64_t fpcr, int op, T a, T b, T d) {
    U x = FN(fb)(a), y = FN(fb)(b), z = FN(fb)(d);
    int nan = FN(isnan)(x) || FN(isnan)(y);
    switch (op) {
    case FOP_SQRT: return FN(nan1)(fpcr, a); // NaN in, or negative -> default NaN
    case FOP_MADD:
        if (FN(isnan)(x) || FN(isnan)(y) || FN(isnan)(z)) {
            if (FN(isqnan)(x) && ((FN(isinf)(y) && FN(iszero)(z)) || (FN(iszero)(y) && FN(isinf)(z))))
                return FN(fv)(DNAN);
            return FN(nan3)(fpcr, a, b, d);
        }
        return FN(fv)(DNAN);
    case FOP_MULX:
        if (!nan) return FN(fv)(((x ^ y) & SGN) | FN(fb)(K(2)));
        break;
    case FOP_RECPS:
        if (!nan) return K(2);
        break;
    case FOP_RSQRTS:
        if (!nan) {
            if ((FN(isinf)(x) && FN(iszero)(y)) || (FN(iszero)(x) && FN(isinf)(y))) return K(1.5);
            return FN(rsqrts)(a, b);
        }
        break;
    case FOP_NMUL: return FN(neg)(FN(nan2)(fpcr, a, b));
    case FOP_ABD: return FN(fv)(FN(fb)(FN(nan2)(fpcr, a, b)) & ~SGN);
    }
    return FN(nan2)(fpcr, a, b);
}

// FMAX/FMIN/FMAXNM/FMINNM (operands already flushed)
SI T FN(minmax)(uint64_t fpcr, int op, T a, T b) {
    U x = FN(fb)(a), y = FN(fb)(b);
    if (__builtin_expect(FN(isnan)(x) || FN(isnan)(y), 0)) {
        if (op == FOP_MAXNM || op == FOP_MINNM) {
            if (FN(isqnan)(x) && !FN(isnan)(y)) return b;
            if (FN(isqnan)(y) && !FN(isnan)(x)) return a;
        }
        return FN(nan2)(fpcr, a, b);
    }
    if (op == FOP_MAX || op == FOP_MAXNM) return a == b ? FN(fv)(x & y) : a > b ? a : b;
    return a == b ? FN(fv)(x | y) : a < b ? a : b;
}
#define FMINMAX(op) ((op) >= FOP_MAX && (op) <= FOP_MINNM)

// FPCR.FZ / RMode path: flush inputs, round in the FPCR mode, flush tiny results (tininess is detected
// before rounding on ARM: a result rounded up to the smallest normal is recomputed toward zero).
SN T FN(slow)(uint64_t fpcr, int op, T a, T b, T d) {
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    if (fpcr & FPCR_FZ) a = FN(flush)(a), b = FN(flush)(b), d = FN(flush)(d);
    if (FMINMAX(op)) return FN(minmax)(fpcr, op, a, b);
    unsigned old = simd_rm_enter(fpcr);
    volatile T va = a, vb = b, vd = d;
    volatile T vr = op == FOP_RSQRTS ? FN(rsqrts)(va, vb) : FN(scalc)(op, va, vb, vd);
    T r = vr;
    if (FBAD(op, r, s)) vr = FN(fix)(fpcr, op, a, b, d), r = vr;
    if ((fpcr & FPCR_FZ) && (FN(fb)(r) & ~SGN) <= MINN && !FN(iszero)(FN(fb)(r))) {
        if ((FN(fb)(r) & ~SGN) == MINN) {
            simd_rm_rz();
            volatile T vz = FN(scalc)(op, va, vb, vd);
            if ((FN(fb)(vz) & ~SGN) < MINN) r = FN(fv)(FN(fb)(r) & SGN);
        } else {
            r = FN(fv)(FN(fb)(r) & SGN);
        }
    }
    simd_rm_leave(old);
    return r;
}

// Ops whose exact result under FZ (DAZ inputs) can satisfy 0 < |z| < MINN and round up to +-MINN under RN.
// For ADD/SUB/ABD with normal/zero inputs, every subnormal sum/diff is an exact integer multiple of ulp(MINN) and
// thus never rounds up to MINN; for SQRT, sqrt(MINN) = 2^(emin/2) >> MINN. Skipping the |r| == MINN test avoids
// both the abs mask and MINN constant loads on these ops.
#define FOP_CAN_TINY(op) ((op) != FOP_ADD && (op) != FOP_SUB && (op) != FOP_ABD && (op) != FOP_SQRT)

// Fast-path results that need a second look: FBAD lanes, and +-smallest normal for ops that can round up to it.
// Under FZ the host runs with FTZ|DAZ, which flushes denormal inputs and tiny results like ARM, but x86 detects
// tininess after rounding: an exact result just below the smallest normal that rounds up to it is flushed on ARM only.
#define FREDO(op, r, PFX) (FOP_CAN_TINY(op) ? (FBAD(op, r, PFX) | (FN(PFX##abs)(r) == FN(fv)(MINN))) : FBAD(op, r, PFX))
// The complement of FREDO for every op but RSQRTS, as one compare: |r| ordered and not the smallest normal (or just
// ordered for !FOP_CAN_TINY).
#define FOK(op, r, PFX) (FOP_CAN_TINY(op) \
    ? ((FN(PFX##abs)(r) < FN(fv)(MINN)) | (FN(PFX##abs)(r) > FN(fv)(MINN))) \
    : ((r) == (r)))
SN T FN(redo)(uint64_t fpcr, int op, T a, T b, T d, T r) {
    if (fpcr & FPCR_FZ) return FN(slow)(fpcr, op, a, b, d);
    return FBAD(op, r, s) ? FN(fix)(fpcr, op, a, b, d) : r;
}

// Scalar FP op (constant op folds the selection). RMode = nearest runs on the host, with or without FZ.
SI T FN(op_fpcr)(uint64_t fpcr, int op, T a, T b, T d) {
    if (simd_directed_fpcr(fpcr)) return FN(slow)(fpcr, op, a, b, d);
#ifdef DKB_FAST_FP
    if (FMINMAX(op)) {
        if (fpcr & FPCR_FZ) a = FN(flush)(a), b = FN(flush)(b);
        return (op == FOP_MAX || op == FOP_MAXNM) ? (a > b ? a : b) : (a < b ? a : b);
    }
    return FN(scalc)(op, a, b, d);
#else
    if (FMINMAX(op)) {
        if (fpcr & FPCR_FZ) a = FN(flush)(a), b = FN(flush)(b);
        return FN(minmax)(fpcr, op, a, b);
    }
    T r = FN(scalc)(op, a, b, d);
    if (__builtin_expect(op == FOP_RSQRTS ? FREDO(op, r, s) : !FOK(op, r, s), 0)) r = FN(redo)(fpcr, op, a, b, d, r);
    return r;
#endif
}
SI T FN(op)(Cpu *c, int op, T a, T b, T d) { return FN(op_fpcr)(c->fpcr, op, a, b, d); }

SN VT FN(vslow)(uint64_t fpcr, int op, VT a, VT b, VT d) {
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(op_fpcr)(fpcr, op, a[i], b[i], d[i]);
    return r;
}

SI VTU FN(vsel)(VTS m, VTU x, VTU y) { return (x & (VTU)m) | (y & ~(VTU)m); }

SI VT FN(vflush)(VT a) {
    VTU u = (VTU)a;
    __asm__("" : "+x"(u));
    VTU mag = u & ~((VTU){} + SGN);
    VTS den = (mag != 0) & ((u & EXPM) == 0);
    return (VT)FN(vsel)(den, u & SGN, u);
}

SI int FN(vany_unord)(VT a, VT b) {
#if defined(__AVX__)
#if NB == 32
    __m128 m = _mm_cmpunord_ps(a, b);
    return !_mm_testz_ps(m, m);
#else
    __m128d m = _mm_cmpunord_pd(a, b);
    return !_mm_testz_pd(m, m);
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#if NB == 32
    return _mm_movemask_ps(_mm_cmpunord_ps(a, b)) != 0;
#else
    return _mm_movemask_pd(_mm_cmpunord_pd(a, b)) != 0;
#endif
#else
    return FN_VRED_OR((a != a) | (b != b)) != 0;
#endif
}

SI int FN(vbad_check)(int op, VT r) {
#if defined(__AVX__)
#if NB == 32
    if (!FOP_CAN_TINY(op)) {
        __m128 m = _mm_cmpunord_ps(r, r);
        return !_mm_testz_ps(m, m);
    }
    __m128 abs_r = _mm_andnot_ps(_mm_set1_ps(-0.0f), r);
    __m128 m = _mm_cmp_ps(abs_r, _mm_set1_ps(FN(fv)(MINN)), _CMP_EQ_UQ);
    if (op == FOP_RSQRTS)
        m = _mm_or_ps(m, _mm_cmp_ps(abs_r, _mm_set1_ps(FRSQ_BIG), _CMP_GE_OQ));
    return !_mm_testz_ps(m, m);
#else
    if (!FOP_CAN_TINY(op)) {
        __m128d m = _mm_cmpunord_pd(r, r);
        return !_mm_testz_pd(m, m);
    }
    __m128d abs_r = _mm_andnot_pd(_mm_set1_pd(-0.0), r);
    __m128d m = _mm_cmp_pd(abs_r, _mm_set1_pd(FN(fv)(MINN)), _CMP_EQ_UQ);
    if (op == FOP_RSQRTS)
        m = _mm_or_pd(m, _mm_cmp_pd(abs_r, _mm_set1_pd(FRSQ_BIG), _CMP_GE_OQ));
    return !_mm_testz_pd(m, m);
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#if NB == 32
    if (!FOP_CAN_TINY(op))
        return _mm_movemask_ps(_mm_cmpunord_ps(r, r)) != 0;
    __m128 abs_r = _mm_andnot_ps(_mm_set1_ps(-0.0f), r);
    __m128 m = _mm_or_ps(_mm_cmpeq_ps(abs_r, _mm_set1_ps(FN(fv)(MINN))), _mm_cmpunord_ps(r, r));
    if (op == FOP_RSQRTS)
        m = _mm_or_ps(m, _mm_cmpge_ps(abs_r, _mm_set1_ps(FRSQ_BIG)));
    return _mm_movemask_ps(m) != 0;
#else
    if (!FOP_CAN_TINY(op))
        return _mm_movemask_pd(_mm_cmpunord_pd(r, r)) != 0;
    __m128d abs_r = _mm_andnot_pd(_mm_set1_pd(-0.0), r);
    __m128d m = _mm_or_pd(_mm_cmpeq_pd(abs_r, _mm_set1_pd(FN(fv)(MINN))), _mm_cmpunord_pd(r, r));
    if (op == FOP_RSQRTS)
        m = _mm_or_pd(m, _mm_cmpge_pd(abs_r, _mm_set1_pd(FRSQ_BIG)));
    return _mm_movemask_pd(m) != 0;
#endif
#else
    return op == FOP_RSQRTS ? FN_VRED_OR(FREDO(op, r, v)) != 0 : FN_VRED_AND(FOK(op, r, v)) == 0;
#endif
}

// Vector FP op: native lanes; any lane FREDO flags (or FPCR.RMode) reruns all lanes through the scalar path.
SI VT FN(vop)(Cpu *c, int op, VT a, VT b, VT d) {
    uint64_t fpcr = c->fpcr;
    if (simd_directed_fpcr(fpcr)) return FN(vslow)(fpcr, op, a, b, d);
    VT r;
    if (FMINMAX(op)) {
        if (fpcr & FPCR_FZ) a = FN(vflush)(a), b = FN(vflush)(b);
#ifndef DKB_FAST_FP
        if (__builtin_expect(FN(vany_unord)(a, b), 0)) return FN(vslow)(fpcr, op, a, b, d);
#endif
#if defined(__x86_64__) || defined(_M_X64)
#if NB == 32
        if (op == FOP_MAX || op == FOP_MAXNM)
            return _mm_and_ps(_mm_max_ps(a, b), _mm_max_ps(b, a));
        return _mm_or_ps(_mm_min_ps(a, b), _mm_min_ps(b, a));
#else
        if (op == FOP_MAX || op == FOP_MAXNM)
            return _mm_and_pd(_mm_max_pd(a, b), _mm_max_pd(b, a));
        return _mm_or_pd(_mm_min_pd(a, b), _mm_min_pd(b, a));
#endif
#else
        VTU x = (VTU)a, y = (VTU)b;
        if (op == FOP_MAX || op == FOP_MAXNM)
            r = (VT)FN(vsel)(a > b, x, FN(vsel)(a == b, x & y, y));
        else
            r = (VT)FN(vsel)(a < b, x, FN(vsel)(a == b, x | y, y));
        return r;
#endif
    }
    r = FN(vcalc)(op, a, b, d);
#ifndef DKB_FAST_FP
    if (__builtin_expect(FN(vbad_check)(op, r), 0))
        return FN(vslow)(fpcr, op, a, b, d);
#endif
    return r;
}

SI VT FN(vfz)(Cpu *c, VT a) { return c->fpcr & FPCR_FZ ? FN(vflush)(a) : a; }

// ---- compares
// On x86-64, rt_fpcr_sync keeps MXCSR.DAZ == FPCR.FZ so host SSE/AVX compares already flush denormal inputs to zero in
// hardware. Expressing NZCV directly as bitfields avoids branches and lets LLVM fold fc_nz(cmp_s(...), cc).
SI uint64_t FN(cmp)(Cpu *c, T a, T b) { // FCMP NZCV
#if !(defined(__x86_64__) || defined(_M_X64))
    a = FN(fz)(c, a), b = FN(fz)(c, b);
#else
    (void)c;
#endif
    return ((uint64_t)(a < b) << 31) | ((uint64_t)(a == b) << 30) |
           ((uint64_t)!(a < b) << 29) | ((uint64_t)!(a <= b || a > b) << 28);
}
// FCMEQ/FCMGE/FCMGT/FACGE/FACGT (op 0..4)
SI VTU FN(vcmp)(Cpu *c, int op, VT a, VT b) {
#if !(defined(__x86_64__) || defined(_M_X64))
    a = FN(vfz)(c, a), b = FN(vfz)(c, b);
#else
    (void)c;
#endif
    if (op >= 3) a = FN(vabs)(a), b = FN(vabs)(b);
    switch (op) {
    case 0: return (VTU)(a == b);
    case 1: case 3: return (VTU)(a >= b);
    default: return (VTU)(a > b);
    }
}

// ---- rounding to integral (FRINT*): rm 0 N, 1 P, 2 M, 3 Z, 4 A; 5 X / 6 I = FPCR mode
// (rint = ties-to-even: the host stays in round-to-nearest outside the slow paths; no roundeven in MinGW's CRT)
SI T FN(rnd)(T x, int rm) {
    switch (rm) {
    case 0: return FN(srint)(x);
    case 1: return FN(sceil)(x);
    case 2: return FN(sfloor)(x);
    case 3: return FN(strunc)(x);
    default: return FN(sround)(x);
    }
}
SI T FN(frint)(Cpu *c, T x, int rm) {
#if defined(__x86_64__) || defined(_M_X64)
    if (rm == 4) x = FN(fz)(c, x);   // vroundss/sd obeys MXCSR.DAZ; roundf/round may not
#else
    x = FN(fz)(c, x);
#endif
#ifdef DKB_FAST_FP_RN
    if (rm >= 5) rm = 0;
#else
    if (rm >= 5) rm = (int)((c->fpcr >> 22) & 3);
#endif
    T r = FN(rnd)(x, rm);
    if (__builtin_expect(r != r, 0)) r = FN(nan1)(c->fpcr, x);
    return r;
}
SI VT FN(vfrint)(Cpu *c, VT x, int rm) {
#if defined(__x86_64__) || defined(_M_X64)
    if (rm == 4) x = FN(vfz)(c, x);
#else
    x = FN(vfz)(c, x);
#endif
#ifdef DKB_FAST_FP_RN
    if (rm >= 5) rm = 0;
#else
    if (rm >= 5) rm = (int)((c->fpcr >> 22) & 3);
#endif
    VT r;
    switch (rm) {
    case 0: r = FN(vrint)(x); break;
    case 1: r = FN(vceil)(x); break;
    case 2: r = FN(vfloor)(x); break;
    case 3: r = FN(vtrunc)(x); break;
    default: r = FN(vround)(x); break;
    }
    if (__builtin_expect(FN(vany_unord)(r, r), 0)) {
        uint64_t fpcr = c->fpcr;
        for (int i = 0; i < NL; i++)
            if (r[i] != r[i]) r[i] = FN(nan1)(fpcr, x[i]);
    }
    return r;
}

// ---- FP -> integer (FCVT[NPMZA][SU], fixed point): saturating, NaN -> 0. ib = 32/64.
SI uint64_t FN(toint)(Cpu *c, T x, int rm, int fbits, int ib, int uns) {
#if defined(__x86_64__) || defined(_M_X64)
    if (rm == 4) x = FN(fz)(c, x);
#else
    x = FN(fz)(c, x);
#endif
    if (fbits) x = x * (T)(1ull << (fbits - 1)) * K(2);
    T r = FN(rnd)(x, rm);
    if (r != r) return 0;
    if (uns) {
        if (r <= K(0)) return 0;
        if (ib == 32) return r >= K(4294967296.0) ? 0xffffffffull : (uint32_t)r;
        return r >= K(18446744073709551616.0) ? ~0ull : (uint64_t)r;
    }
    if (ib == 32) return r >= K(2147483648.0) ? 0x7fffffffull : r < K(-2147483648.0) ? 0x80000000ull : (uint32_t)(int32_t)r;
    return r >= K(9223372036854775808.0) ? 0x7fffffffffffffffull : r < K(-9223372036854775808.0) ? 0x8000000000000000ull
                                                                                              : (uint64_t)(int64_t)r;
}

// ---- integer -> FP (SCVTF/UCVTF, fixed point), rounded in the FPCR mode
SN T FN(fromint_slow)(uint64_t fpcr, uint64_t v, int ib, int uns, int fbits) {
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    unsigned old = simd_rm_enter(fpcr);
    volatile uint64_t vv = v;
    volatile T r;
    if (uns) r = ib == 32 ? (T)(uint32_t)vv : (T)vv;
    else r = ib == 32 ? (T)(int32_t)vv : (T)(int64_t)vv;
    simd_rm_leave(old);
    T x = r;
    if (fbits) x = x / (T)(1ull << (fbits - 1)) / K(2);
    return x;
}
SI T FN(fromint)(Cpu *c, uint64_t v, int ib, int uns, int fbits) {
#ifndef DKB_FAST_FP_RN
    uint64_t fpcr = c->fpcr;
    if (__builtin_expect(fpcr & FPCR_RM, 0)) return FN(fromint_slow)(fpcr, v, ib, uns, fbits);
#else
    (void)c;
#endif
    T r;
    if (uns) r = ib == 32 ? (T)(uint32_t)v : (T)v;
    else r = ib == 32 ? (T)(int32_t)v : (T)(int64_t)v;
    if (fbits) r = r / (T)(1ull << (fbits - 1)) / K(2);
    return r;
}

// ---- reciprocal estimates (bit-exact ARMv8.0 pseudocode)
SI T FN(recpe)(Cpu *c, T a) {
    U x = FN(fb)(FN(fz)(c, a)), s = x & SGN;
    if (FN(isnan)(x)) return FN(nan1)(c->fpcr, a);
    if (FN(isinf)(x)) return FN(fv)(s);
    if (FN(iszero)(x)) return FN(fv)(s | EXPM);
    U mag = x & ~SGN;
    if (mag < ((U)1 << (MB - 2))) { // |x| < 2^(emin - 2): result overflows
#ifdef DKB_FAST_FP_RN
        int rm = 0;
#else
        int rm = (c->fpcr >> 22) & 3;
#endif
        int inf = rm == 0 || (rm == 1 && !s) || (rm == 2 && s);
        return FN(fv)(s | (inf ? EXPM : EXPM - 1));
    }
    int64_t e = (int64_t)(mag >> MB);
    U frac = mag & (((U)1 << MB) - 1);
    if ((c->fpcr & FPCR_FZ) && e >= (int64_t)((1 << EB) - 3)) return FN(fv)(s); // result would be tiny
    if (e == 0) {
        if (!(frac >> (MB - 1))) e = -1, frac = (frac << 2) & (((U)1 << MB) - 1);
        else frac = (frac << 1) & (((U)1 << MB) - 1);
    }
    int scaled = 256 | (int)(frac >> (MB - 8));
    int64_t re = (int64_t)((1 << EB) - 3) - e;
    U est = (U)simd_recip_tab[scaled - 256]; // 8 fraction bits
    U f = est << (MB - 8);
    if (re == 0) f = (f >> 1) | ((U)1 << (MB - 1));
    else if (re == -1) f = (f >> 2) | ((U)1 << (MB - 2)), re = 0;
    return FN(fv)(s | ((U)re << MB) | f);
}
SI T FN(rsqrte)(Cpu *c, T a) {
    U x = FN(fb)(FN(fz)(c, a)), s = x & SGN;
    if (FN(isnan)(x)) return FN(nan1)(c->fpcr, a);
    if (FN(iszero)(x)) return FN(fv)(s | EXPM);
    if (s) return FN(fv)(DNAN);
    if (FN(isinf)(x)) return K(0);
    int64_t e = (int64_t)(x >> MB);
    U frac = x & (((U)1 << MB) - 1);
    if (e == 0) {
        while (!(frac >> (MB - 1))) frac <<= 1, e--;
        frac = (frac << 1) & (((U)1 << MB) - 1);
    }
    int scaled = (e & 1) ? 128 | (int)(frac >> (MB - 7)) : 256 | (int)(frac >> (MB - 8));
    int64_t re = ((int64_t)(3 * ((1 << (EB - 1)) - 1) - 1) - e) / 2; // (380 - e) / 2, (3068 - e) / 2
    U est = (U)simd_rsqrt_tab[scaled - 128];
    return FN(fv)(((U)re << MB) | (est << (MB - 8)));
}
SI T FN(recpx)(Cpu *c, T a) {
    U x = FN(fb)(FN(fz)(c, a)), s = x & SGN;
    if (FN(isnan)(x)) return FN(nan1)(c->fpcr, a);
    if (!(x & EXPM)) return FN(fv)(s | (EXPM - MINN));
    return FN(fv)(s | (~x & EXPM));
}

// Function-local lazy FCMP helpers (recomp/flags.py): keep the compared operands in Flags F so FCMP + B.cc / CSEL
// folds to a single host ucomiss/ucomisd + jcc/cmov instead of packing and unpacking NZCV. On x86-64, rt_fpcr_sync
// keeps MXCSR.DAZ == FPCR.FZ so host compares already flush denormal inputs in hardware (gen.py disables lazy FCMP in
// functions that execute MSR FPCR / rt_fpcr_sync).
SI void FN(ffcmp)(Flags *f, Cpu *c, T a, T b) {
#if !(defined(__x86_64__) || defined(_M_X64))
    a = FN(fz)(c, a), b = FN(fz)(c, b);
#else
    (void)c;
#endif
    f->FA = a;
    f->FB = b;
}
SI int FN(fc_fcmp)(const Flags *f, int cc) {
    T a = f->FA, b = f->FB;
    switch (cc) {
    case CC_EQ: return a == b;
    case CC_NE: return !(a == b);
    case CC_CS: case CC_PL: return !(a < b);
    case CC_CC: case CC_MI: return a < b;
    case CC_VS: return __builtin_isunordered(a, b);
    case CC_VC: return !__builtin_isunordered(a, b);
    case CC_HI: return !(a <= b);
    case CC_LS: return a <= b;
    case CC_GE: return a >= b;
    case CC_LT: return !(a >= b);
    case CC_GT: return a > b;
    default: return !(a > b);
    }
}
SI uint64_t FN(fnz_fcmp)(const Flags *f) {
    T a = f->FA, b = f->FB;
    return ((uint64_t)(a < b) << 31) | ((uint64_t)(a == b) << 30) |
           ((uint64_t)!(a < b) << 29) | ((uint64_t)__builtin_isunordered(a, b) << 28);
}

#undef FN
#undef SGN
#undef EXPM
#undef QB
#undef DNAN
#undef MINN
#undef VK
#undef K
#undef FRSQ_BIG
#undef FBAD
#undef FOP_CAN_TINY
#undef FREDO
#undef FOK
#undef FN_VRED_OR
#undef FN_VRED_AND

"""Rewrites a SPIR-V module that uses 8-bit float (E4M3) cooperative matrices into one that keeps the same bytes in
8-bit unsigned integer matrices and converts in software (fp8soft.py), for GPUs without the conversion instructions.

    python3 fp8rewrite.py in.spv out.spv        exit 0: rewritten, 3: the module has no 8-bit float type (copied)

What changes, and nothing else:
  - `OpTypeFloat 8 Float8E4M3EXT` becomes the module's 8-bit unsigned integer type (declared if it has none), so
    every load and store of such a matrix moves the same bytes as before;
  - `OpFConvert` from a float matrix to such a matrix becomes fp8soft.encode;
  - `OpFConvert` from such a matrix to a float matrix becomes fp8soft.decode;
  - `OpCooperativeMatrixMulAddKHR` gets its 8-bit operands decoded to 16-bit float matrices of the same use first
    (every E4M3 value is exact in 16 bits);
  - the Float8 capabilities and the SPV_EXT_float8 extension are dropped, Int8 is declared.
Any other instruction that produces or consumes an 8-bit float matrix, apart from load, store, variables, copies and
function plumbing, stops the rewrite with an error naming it: the 16 passes of frame generation 4.0.2 use only the
shapes above, and a new shape must be looked at, not guessed.
"""
import re
import shutil
import subprocess
import sys
import tempfile

import fp8soft

PLUMBING = {"OpLoad", "OpStore", "OpVariable", "OpCopyObject", "OpFunctionParameter", "OpFunctionCall", "OpReturnValue",
            "OpCompositeConstruct", "OpCompositeExtract", "OpPhi", "OpCooperativeMatrixLoadKHR",
            "OpCooperativeMatrixStoreKHR", "OpName", "OpMemberName", "OpDecorate", "OpCooperativeMatrixLengthKHR",
            "OpAccessChain", "OpFunction", "OpSelect", "OpUndef", "OpConstantNull"}


class RewriteError(Exception):
    pass


def rewrite_text(text):
    lines = text.splitlines()
    ids = lambda s: re.findall(r"%[\w.]+", s)
    fp8 = [m.group(1) for l in lines for m in [re.match(r"\s*(%[\w.]+) = OpTypeFloat 8 ", l)] if m]
    if not fp8:
        return None
    if len(fp8) != 1:
        raise RewriteError("more than one 8-bit float type")
    fp8 = fp8[0]

    scalars, consts, mats, typeof = {}, {}, {}, {}
    for l in lines:
        m = re.match(r"\s*(%[\w.]+) = (Op\w+)\s*(.*)$", l)
        if not m:
            continue
        r, op, rest = m.groups()
        if op == "OpTypeInt":
            w, sg = rest.split()
            scalars.setdefault({("8", "0"): "u8", ("32", "0"): "u32"}.get((w, sg), "i%s_%s" % (w, sg)), r)
        elif op == "OpTypeFloat" and r != fp8:
            scalars.setdefault("f" + rest.split()[0], r)
        elif op == "OpConstant":
            t, v = rest.split()[:2]
            consts[r] = (t, v)
        elif op == "OpTypeCooperativeMatrixKHR":
            comp, scope, rows, cols, use = rest.split()
            mats[r] = (comp, scope, rows, cols, use)
        elif not op.startswith("OpType") and ids(rest):
            typeof[r] = ids(rest)[0]
    f8mats = {k for k, v in mats.items() if v[0] == fp8}
    if not f8mats:
        raise RewriteError("an 8-bit float type but no matrix of it")
    shapes = {v[1:4] for k, v in mats.items() if k in f8mats}
    if len(shapes) != 1:
        raise RewriteError("8-bit float matrices of more than one shape")
    scope, rows, cols = shapes.pop()
    use_of = lambda t: int(consts[mats[t][4]][1])
    kind_of = {v: k for k, v in scalars.items()}

    had_u8 = "u8" in scalars
    u8 = scalars.get("u8", fp8)          # with no 8-bit integer type of its own, the float type's id becomes it
    scalars["u8"] = u8
    e = fp8soft.Emit(scope=scope, rows=rows, cols=cols,
                     scalars={k: v for k, v in scalars.items() if k in ("u8", "u32", "f32", "f16")})
    for cid, (t, v) in consts.items():
        if t == scalars.get("u32") and v.isdigit():
            e.use_ids.setdefault(int(v), cid)
    for t, (comp, sc, ro, co, use) in mats.items():
        if (sc, ro, co) == (scope, rows, cols):
            kind = "u8" if comp == fp8 else kind_of.get(comp)
            if kind in ("u8", "u32", "f32", "f16"):
                e.known.setdefault(("mat", kind, use_of(t)), t)

    out, first_fn, first_type, sites = [], None, None, {"encode": 0, "decode": 0, "muladd": 0}
    int8_done = False
    for l in lines:
        m = re.match(r"(\s*)(?:(%[\w.]+) = )?(Op\w+)\s*(.*)$", l)
        if not m:
            out.append(l)
            continue
        ind, r, op, rest = m.groups()
        if op == "OpCapability" and rest.strip() in ("Float8EXT", "Float8CooperativeMatrixEXT"):
            continue
        if op == "OpExtension" and "SPV_EXT_float8" in rest:
            continue
        if op == "OpCapability" and not int8_done:
            int8_done = True
            for cap in ("Int8", "Float16"):     # the byte matrices, and the 16-bit matrices MulAdd operands decode to
                if not any(re.match(r"\s*OpCapability %s\s*$" % cap, x) for x in lines):
                    out.append(ind + "OpCapability " + cap)
        if first_type is None and op.startswith("OpType"):
            first_type = len(out)
        if op == "OpFunction" and first_fn is None:
            first_fn = len(out)
        if r == fp8:
            if not had_u8:
                out.append("%s%s = OpTypeInt 8 0" % (ind, fp8))
            continue
        a = ids(rest)
        rt = a[0] if r and a else None
        args = a[1:] if r else a
        touches = (rt in f8mats) or any(typeof.get(x) in f8mats for x in args)
        if not touches or op.startswith("OpType") or op in PLUMBING:
            out.append(l)
            continue
        e.body = []
        if op == "OpFConvert" and rt in f8mats:
            src = args[0]
            st = typeof[src]
            if kind_of.get(mats[st][0]) != "f32":
                raise RewriteError("conversion to 8-bit float from a matrix that is not 32-bit float: " + l.strip())
            res = fp8soft.encode(e, src, use_of(st), use_of(rt))
            sites["encode"] += 1
        elif op == "OpFConvert" and typeof.get(args[0]) in f8mats:
            kind = kind_of.get(mats[rt][0])
            if kind not in ("f32", "f16"):
                raise RewriteError("conversion from 8-bit float to an unexpected type: " + l.strip())
            res = fp8soft.decode(e, args[0], use_of(typeof[args[0]]), kind, use_of(rt))
            sites["decode"] += 1
        elif op == "OpCooperativeMatrixMulAddKHR":
            new = list(args)
            for i in (0, 1):
                t = typeof.get(args[i])
                if t in f8mats:
                    new[i] = fp8soft.decode(e, args[i], use_of(t), "f16", use_of(t))
            if typeof.get(args[2]) in f8mats or rt in f8mats:
                raise RewriteError("an 8-bit float accumulator: " + l.strip())
            out.extend(ind + x for x in e.body)
            out.append("%s%s = %s %s %s%s" % (ind, r, op, rt, " ".join(new), rest[rest.index(args[2]) + len(args[2]):]))
            sites["muladd"] += 1
            continue
        else:
            raise RewriteError("an 8-bit float matrix in an instruction the rewrite does not know: " + l.strip())
        out.extend(ind + x for x in e.body)
        out.append("%s%s = OpCopyObject %s %s" % (ind, r, rt, res))
    if had_u8:
        out = [re.sub(re.escape(fp8) + r"(?![\w.])", u8, l) for l in out]
    out[first_fn:first_fn] = ["         " + d for d in e.decls]
    out[first_type:first_type] = ["               " + d for d in e.decor]
    return "\n".join(out) + "\n", sites


def rewrite_file(src, dst):
    text = subprocess.run(["spirv-dis", src], capture_output=True, text=True, check=True).stdout
    res = rewrite_text(text)
    if res is None:
        shutil.copyfile(src, dst)
        return None
    new, sites = res
    with tempfile.NamedTemporaryFile("w", suffix=".spvasm", delete=False) as f:
        f.write(new)
    r = subprocess.run(["spirv-as", "--target-env", "vulkan1.3", "-o", dst, f.name], capture_output=True, text=True)
    if r.returncode:
        raise RewriteError("spirv-as: %s (text kept in %s)" % (r.stderr.strip()[:300], f.name))
    return sites


if __name__ == "__main__":
    try:
        s = rewrite_file(sys.argv[1], sys.argv[2])
    except RewriteError as x:
        print("fp8rewrite: %s" % x, file=sys.stderr)
        sys.exit(1)
    if s is None:
        sys.exit(3)
    print("fp8rewrite: %s" % " ".join("%s=%d" % kv for kv in sorted(s.items())))

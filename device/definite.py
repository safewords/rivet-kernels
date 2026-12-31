#!/usr/bin/env python3
"""Gives every pointer of a retargeted kernel module one definite address space.

    definite.py <opt> <in.ll> <out.ll>

`retarget.py` leaves every pointer generic, which Intel's compiler accepts. Mesa's
OpenCL compiler (rusticl, the one an AMD card gets without ROCm) has no generic
pointers, and no tables in global memory either. So for Mesa:

- the tables move to constant memory, and are read as that;
- everything is inlined into the kernel, so a pointer's origin is in sight;
- a pointer read from global memory is global. That is only true while no kernel
  writes the address of a local to global memory, so that is checked;
- where LLVM merged a read of a local with a read of global memory, the read is
  split again into one of each;
- addresses are worked out as numbers, and division is done again to the last
  bit: what Mesa makes of either is not what was asked (`numbers`, `DIVIDE`).

Whatever cannot be proven stops the build. A guess here would read the wrong
memory without a word.
"""

import re
import subprocess
import sys

NAME = r'(?:"[^"]*"|[-a-zA-Z$._0-9]+)'
G4, G1, G2 = "ptr addrspace(4)", "ptr addrspace(1)", "ptr addrspace(2)"
SPACES = {"ptr": "local", G1: "global", G2: "table"}
SIDES = ["local", "global", "table"]
INFER = "sroa,early-cse,infer-address-spaces,sroa,early-cse,infer-address-spaces,dce"


def refuse(why, line=""):
    sys.exit(f"definite.py: {why}\n    {line.strip()}")


def opt(tool, text, passes):
    done = subprocess.run(
        [tool, "-S", f"-passes={passes},verify"], input=text, capture_output=True, text=True
    )
    if done.returncode:
        refuse("opt: " + done.stderr[:2000])
    return done.stdout


def nulls(text):
    """The null pointer is the same in every address space."""
    text = re.sub(r"addrspacecast \(ptr(?: addrspace\(\d\))? null to ptr(?: addrspace\(\d\))?\)", "null", text)
    return text


# Division as IEEE has it, for the encoders' decisions to be the same on every
# card. Mesa's is a product with an approximate reciprocal, some units off. That
# is where this starts, with the two mantissas; the remainder, in integers, says
# how far to go from there. (No quotient is halfway between two floats.) What is
# not finite and normal on both sides and in the result is left to Mesa.
DIVIDE = """
define internal float @rt.divide(float %a, float %b) alwaysinline {
  %plain = fdiv float %a, %b
  %ab = bitcast float %a to i32
  %bb = bitcast float %b to i32
  %signs = xor i32 %ab, %bb
  %sign = and i32 %signs, -2147483648
  %ae.s = lshr i32 %ab, 23
  %ae = and i32 %ae.s, 255
  %be.s = lshr i32 %bb, 23
  %be = and i32 %be.s, 255
  %am.f = and i32 %ab, 8388607
  %am.1 = or i32 %am.f, 8388608
  %bm.f = and i32 %bb, 8388607
  %bm = or i32 %bm.f, 8388608
  %less = icmp ult i32 %am.1, %bm
  %down = zext i1 %less to i32
  %am = shl i32 %am.1, %down
  %amf = uitofp i32 %am to float
  %bmf = uitofp i32 %bm to float
  %ratio = fdiv float %amf, %bmf
  %scaled = fmul float %ratio, 8388608.0
  %q.0 = fptosi float %scaled to i32
  %top = shl i32 %am, 23
  %of.0 = mul i32 %q.0, %bm
  %rem.0 = sub i32 %top, %of.0
  %remf = sitofp i32 %rem.0 to float
  %off = fdiv float %remf, %bmf
  %k = fptosi float %off to i32
  %q.1 = add i32 %q.0, %k
  %of.1 = mul i32 %k, %bm
  %rem = sub i32 %rem.0, %of.1
  %twice = shl i32 %rem, 1
  %over = icmp sgt i32 %twice, %bm
  %up = zext i1 %over to i32
  %least = sub i32 0, %bm
  %under = icmp slt i32 %twice, %least
  %back = sext i1 %under to i32
  %q.2 = add i32 %q.1, %up
  %q = add i32 %q.2, %back
  %e.0 = sub i32 %ae, %be
  %e.1 = add i32 %e.0, 127
  %e = sub i32 %e.1, %down
  %e.s = shl i32 %e, 23
  %frac = sub i32 %q, 8388608
  %mag = add i32 %e.s, %frac
  %bits = or i32 %mag, %sign
  %exact = bitcast i32 %bits to float
  %ae.m = add i32 %ae, -1
  %ae.ok = icmp ult i32 %ae.m, 254
  %be.m = add i32 %be, -1
  %be.ok = icmp ult i32 %be.m, 254
  %e.m = add i32 %e, -1
  %e.ok = icmp ult i32 %e.m, 254
  %ok.0 = and i1 %ae.ok, %be.ok
  %ok = and i1 %ok.0, %e.ok
  %r = select i1 %ok, float %exact, float %plain
  ret float %r
}
"""


def divided(text):
    """Every division through [`DIVIDE`]."""
    text, n = re.subn(r"= fdiv float ([^,]+), (.+)", r"= call float @rt.divide(float \1, float \2)", text)
    if re.search(r"= (fdiv|frem) |@llvm\.sqrt", text):
        refuse("arithmetic that Mesa does not round", re.search(r".*(= (fdiv|frem) |@llvm\.sqrt).*", text)[0])
    return text + DIVIDE if n else text


def functions(text, change):
    """The module with `change(head, lines)` applied to each function's body."""
    out, body = [], None
    for line in text.split("\n"):
        if line.startswith("define"):
            body = [line]
        elif body is None:
            out.append(line)
        else:
            body.append(line)
            if line == "}":
                out += change(body[0], body[1:])
                body = None
    return "\n".join(out)


def tables(text):
    """Tables to constant memory, and every function into its kernel."""
    text = re.sub(rf"(?m)^(@{NAME} = internal unnamed_addr )addrspace\(1\)( constant)", r"\1addrspace(2)\2", text)
    if re.search(r"(?m)^@.*addrspace\(1\)", text):
        refuse("a global that is not a constant table", re.search(r"(?m)^@.*addrspace\(1\).*", text)[0][:200])

    text = re.sub(rf"ptr addrspace\(1\) (@{NAME}) to ptr addrspace\(4\)", r"ptr addrspace(2) \1 to ptr addrspace(4)", text)
    if re.search(rf"addrspace\(1\) @{NAME}", text):
        refuse("a table is used in a way this does not know", re.search(rf".*addrspace\(1\) @{NAME}.*", text)[0][:200])
    # A function's address is not taken, so it is only named where it is called.
    return functions(text, lambda head, lines: [head if "spir_kernel" in head else head[:-2] + " alwaysinline {"] + lines)


def loaded(text):
    """A pointer read from global memory is global. How many were not known yet."""
    count = 0

    def change(head, lines):
        nonlocal count
        out = []
        for line in lines:
            m = re.fullmatch(rf"  (%{NAME}) = load ptr addrspace\(4\), (ptr addrspace\(1\) .*)", line)
            if m:
                count += 1
                out += [f"  %rt.lp.{count}.{ROUND} = load {G1}, {m[2]}", f"  {m[1]} = addrspacecast {G1} %rt.lp.{count}.{ROUND} to {G4}"]
            else:
                # An integer made into a pointer is an address the host or another
                # kernel wrote down, so global too; `settle` refuses the other way.
                m = re.fullmatch(rf"  (%{NAME}) = inttoptr (.*) to ptr addrspace\(4\)", line)
                if m:
                    count += 1
                    out += [f"  %rt.ip.{count}.{ROUND} = inttoptr {m[2]} to {G1}", f"  {m[1]} = addrspacecast {G1} %rt.ip.{count}.{ROUND} to {G4}"]
                else:
                    out.append(line)
        return [head] + out

    return functions(text, change), count


def settle(text):
    """Gives each pointer that is still generic its space, or both where it has two."""
    return functions(text, settle_function)


def settle_function(head, lines):
    origin, parents = {}, {}
    for line in lines:
        m = re.match(rf"  (%{NAME}) = (.*)", line)
        if not m:
            continue
        name, what = m[1], m[2]
        if c := re.fullmatch(rf"addrspacecast (ptr(?: addrspace\([12]\))?) (.*) to ptr addrspace\(4\)", what):
            origin[name] = {SPACES[c[1]]}
        elif re.match(r"load ptr addrspace\(4\), ptr %", what):
            # A pointer kept in a local: `store` below makes sure it is global.
            origin[name] = {"global"}
        elif c := re.match(rf"getelementptr .*?, ptr addrspace\(4\) (%{NAME}),", what):
            parents[name] = [c[1]]
        elif re.match(r"phi ptr addrspace\(4\)", what):
            parents[name] = re.findall(rf"\[ ([^,]+), %{NAME} \]", what)
        elif c := re.fullmatch(rf"select i1 [^,]+, ptr addrspace\(4\) ([^,]+), ptr addrspace\(4\) ([^,]+)", what):
            parents[name] = [c[1], c[2]]
        elif re.match(r"\S+ .*\bptr addrspace\(4\) ", what) and not re.match(r"(load|ptrtoint|icmp|addrspacecast) ", what):
            refuse("a generic pointer this does not know", line)
    space = {n: set(origin.get(n, ())) for n in {**origin, **parents}}
    changed = True
    while changed:
        changed = False
        for name, froms in parents.items():
            union = set(space[name])
            for f in froms:
                if f in ("null", "undef", "poison"):
                    continue
                if f not in space:
                    refuse(f"nothing is known about {f}", name)
                union |= space[f]
            if union != space[name]:
                space[name], changed = union, True

    def one(value, line):
        """The single space of `value`, or "both" where it has more."""
        if value in ("null", "undef", "poison"):
            return "global"
        found = space.get(value) or refuse(f"nothing is known about {value}", line)
        return next(iter(found)) if len(found) == 1 else "both"

    typed = {side: kind for kind, side in SPACES.items()}

    def named(value, what):
        quote = '"' if value[1] == '"' else ""
        return f"%{quote}rt.{what}.{value[1:].strip(chr(34))}{quote}"

    def half(value, side):
        if value in ("undef", "poison", "null"):
            return value
        return named(value, side) if side in space[value] else "null"

    def tag(value):
        """Which of [`SIDES`] a pointer is of, as a number."""
        kind = one(value, value)
        return half_tag(value) if kind == "both" else str(SIDES.index(kind))

    def half_tag(value):
        return named(value, "tag")

    # A local's address may be a number only to be taken from another one's, which
    # is a distance within an array. Made into a pointer again it would be lost.
    numbers = {}
    for line in lines:
        if c := re.fullmatch(rf"  (%{NAME}) = ptrtoint ptr addrspace\(4\) (%{NAME}) to i64", line):
            if c[2] in space and space[c[2]] == {"local"}:
                numbers[c[1]] = line
    distances = set(numbers)
    for line in lines if numbers else ():
        for value in distances.intersection(re.findall(rf"%{NAME}", line)):
            c = re.fullmatch(rf"  %{NAME} = sub i64 (%{NAME}), (%{NAME})", line)
            if line != numbers[value] and not (c and c[1] in numbers and c[2] in numbers):
                refuse("the address of a local is used as a number", line)

    out, block, renamed, splits = [], None, {}, 0
    for line in lines:
        if m := re.match(rf"({NAME}):", line):
            block = m[1]
            out.append(line)
            continue
        m = re.match(rf"  (%{NAME}) = (.*)", line)
        name, what = (m[1], m[2]) if m else (None, line.strip())
        if name in space:
            sides = [side for side in SIDES if side in space[name]]
            if c := re.fullmatch(rf"addrspacecast ptr(?: addrspace\([12]\))? (.*) to ptr addrspace\(4\)", what):
                side = sides[0]
                out.append(f"  {half(name, side)} = getelementptr i8, {typed[side]} {c[1]}, i64 0")
            elif what.startswith("load "):
                out.append(f"  {half(name, 'global')} = " + what.replace(G4, G1, 1))
            elif what.startswith("getelementptr"):
                for side in sides:
                    c = re.match(rf"(getelementptr .*?, )ptr addrspace\(4\) (%{NAME})(,.*)", what)
                    first = re.sub(r"getelementptr (inbounds |nuw |nusw )*", "getelementptr ", c[1])
                    out.append(f"  {half(name, side)} = {first}{typed[side]} {half(c[2], side)}{c[3]}")
                if len(sides) > 1:
                    out.append(f"  {half_tag(name)} = or i32 {tag(c[2])}, 0")
            elif what.startswith("phi"):
                pairs = re.findall(rf"\[ ([^,]+), (%{NAME}) \]", what)
                for side in sides:
                    out.append(f"  {half(name, side)} = phi {typed[side]} " + ", ".join(f"[ {half(v, side)}, {b} ]" for v, b in pairs))
                if len(sides) > 1:
                    out.append(f"  {half_tag(name)} = phi i32 " + ", ".join(f"[ {tag(v)}, {b} ]" for v, b in pairs))
            else:
                c = re.fullmatch(rf"select i1 ([^,]+), ptr addrspace\(4\) ([^,]+), ptr addrspace\(4\) ([^,]+)", what)
                for side in sides:
                    out.append(f"  {half(name, side)} = select i1 {c[1]}, {typed[side]} {half(c[2], side)}, {typed[side]} {half(c[3], side)}")
                if len(sides) > 1:
                    out.append(f"  {half_tag(name)} = select i1 {c[1]}, i32 {tag(c[2])}, i32 {tag(c[3])}")
            continue
        if G4 not in line:
            out.append(line)
            continue
        if c := re.fullmatch(rf"store ptr addrspace\(4\) ([^,]+), ptr (%.*)", what):
            if one(c[1], line) != "global":
                refuse("the address of a local is stored", line)
            out.append(f"  store {G1} {half(c[1], 'global')}, ptr {c[2]}")
            continue
        if what.startswith("store ptr"):
            refuse("a pointer is stored outside a local", line)
        if c := re.fullmatch(rf"ptrtoint ptr addrspace\(4\) (%{NAME}) to i64", what):
            side = one(c[1], line)
            if side == "both" or side == "local" and name not in distances:
                refuse("the address of a local becomes a number", line)
            out.append(line.replace(f"{G4} {c[1]}", f"{typed[side]} {half(c[1], side)}"))
            continue
        if c := re.fullmatch(rf"addrspacecast ptr addrspace\(4\) (%{NAME}) to (ptr(?: addrspace\([12]\))?)", what):
            side = SPACES[c[2]]
            if one(c[1], line) != side:
                refuse("a pointer is cast to a space it is not of", line)
            out.append(f"  {name} = getelementptr i8, {typed[side]} {half(c[1], side)}, i64 0")
            continue
        used = re.findall(rf"ptr addrspace\(4\) (%{NAME})", line)
        kinds = {one(u, line) for u in used}
        if what.startswith("store") and "table" in set().union(*(space[u] for u in used)):
            refuse("a table is written", line)
        if "both" not in kinds:
            if "call" in what:
                refuse("a call with a generic pointer", line)
            for u in used:
                side = one(u, line)
                line = line.replace(f"{G4} {u}", f"{typed[side]} {half(u, side)}")
            out.append(line)
            continue
        if len(used) != 1 or not re.match(r"(load|store) ", what) or block is None:
            refuse("a pointer of two spaces is used in a way this does not know", line)
        # One access becomes one for each space, with branches around them.
        splits += 1
        u, here = used[0], f"rt.split.{splits}"
        sides = [side for side in SIDES if side in space[u]]
        met = []
        for i, side in enumerate(sides):
            if i + 1 < len(sides):
                out.append(f"  %{here}.is.{side} = icmp eq i32 {tag(u)}, {SIDES.index(side)}")
                out.append(f"  br i1 %{here}.is.{side}, label %{here}.{side}, label %{here}.not.{side}")
            out.append(f"{here}.{side}:")
            access = what.replace(f"{G4} {u}", f"{typed[side]} {half(u, side)}")
            out.append(f"  %{here}.{side}.v = {access}" if name else f"  {access}")
            out.append(f"  br label %{here}.j")
            met.append(f"[ %{here}.{side}.v, %{here}.{side} ]")
            if i + 2 < len(sides):
                out.append(f"{here}.not.{side}:")
        text = "\n".join(out)
        last = len(sides) - 1
        text = text.replace(f"label %{here}.not.{sides[last - 1]}\n", f"label %{here}.{sides[last]}\n")
        out = text.split("\n")
        out.append(f"{here}.j:")
        if name:
            kind = re.match(r"load (?:volatile )?([^,]+),", what)[1]
            out.append(f"  {name} = phi {kind} " + ", ".join(met))
        renamed[f"%{block}"] = f"%{here}.j"
    # A block that was split ends under another name.
    done = []
    for line in out:
        if " = phi " in line and "%rt.split." not in line.split(" = phi ")[1].split(",")[-1]:
            line = re.sub(rf", (%{NAME}) \]", lambda m: f", {renamed.get(m[1], m[1])} ]", line)
        done.append(line)
    return [head] + done


def numbers(text):
    """Every address that a kernel works out is a number until memory is reached.

    Mesa unrolls loops, and first saves what is used after them. It leaves out
    pointers that a later loop or branch starts from, and that then starts from
    nothing. (`nir_convert_loop_to_lcssa`, in 25.2 and as much in 26.1: an
    encoder's packer lost words, and nothing said so.) Numbers it does save.

    All pointers to global memory are treated so. One to a local or a table only
    if branches choose it, since Mesa keeps the others in registers.
    """
    return functions(text, numbers_function)


POINTER = r"ptr(?: addrspace\([12]\))?"


def numbers_function(head, lines):
    made = {}
    for line in lines:
        if m := re.match(rf"  (%{NAME}) = (getelementptr|phi|select|load|alloca|inttoptr|atomicrmw|call)\b(.*)", line):
            kind = m[2]
            what = f"{kind}{m[3]}"
            if kind == "getelementptr":
                c = re.fullmatch(rf"getelementptr (?:inbounds |nuw |nusw )*(i8|\[\d+ x i8\]), ({POINTER}) (%{NAME}|@{NAME}|null), (i\d+) ([^,]+)", what)
                if not c:
                    c = re.match(rf"getelementptr (?:inbounds |nuw |nusw )*[^,]+, ({POINTER}) ", what)
                    refuse("a place in memory that this does not know", line) if c and c[1] == G1 else None
                    continue
                size = 1 if c[1] == "i8" else int(c[1][1:].split()[0])
                made[m[1]] = ("place", c[2], (c[3], size, c[4], c[5]))
            elif kind == "phi" and (c := re.match(rf"phi ({POINTER}) (\[.*)", what)):
                made[m[1]] = ("phi", c[1], re.findall(rf"\[ ([^,]+), (%{NAME}) \]", c[2]))
            elif kind == "select" and (c := re.fullmatch(rf"select i1 ([^,]+), ({POINTER}) ([^,]+), {POINTER} ([^,]+)", what)):
                made[m[1]] = ("select", c[2], (c[1], c[3], c[4]))
            elif kind == "load" and (c := re.match(rf"load ({POINTER}),", what)):
                made[m[1]] = ("known", c[1], None)
            elif kind == "inttoptr":
                c = re.fullmatch(rf"inttoptr i64 (.*) to ({POINTER})", what) or refuse("a number that this does not know", line)
                made[m[1]] = ("number", c[2], c[1])
            elif kind == "alloca":
                made[m[1]] = ("known", "ptr", None)
    for kind, name in re.findall(rf"({POINTER}) (%{NAME})", head):
        made[name] = ("known", kind, None)

    def froms(name):
        how, _, of = made[name]
        found = {"place": lambda: [of[0]], "phi": lambda: [v for v, _ in of], "select": lambda: of[1:]}
        return found.get(how, list)()

    # No longer pointers but where they are used: the global ones, and those that
    # branches choose with what is worked out from them.
    gone = {n for n, (how, kind, _) in made.items() if how in ("phi", "select") or kind == G1 and how in ("place", "number")}
    while more := {n for n, m in made.items() if m[0] == "place" and n not in gone and m[2][0] in gone}:
        gone |= more
    # Those that are needed as numbers.
    wanted, look = set(), list(gone)
    while look:
        for name in froms(look.pop()):
            if name in made and name not in wanted:
                wanted.add(name)
                look.append(name)
    wanted |= gone

    nils = {}

    def number(value, kind):
        if value in ("undef", "poison"):
            return value
        if value == "null":
            # To Mesa the null of locals is not 0, which is one's address.
            return "0" if kind == G1 else nils.setdefault(kind, f"%rt.nil.{SPACES[kind]}")
        if value.startswith("@"):
            return nils.setdefault((kind, value), f"%rt.table.{len(nils)}")
        if value not in wanted:
            refuse(f"no number for {value}")
        quote = '"' if value[1] == '"' else ""
        return f"%{quote}rt.n.{value[1:].strip(chr(34))}{quote}"

    count, out, start = 0, [], []
    for line in lines:
        m = re.match(rf"  (%{NAME}) = ", line)
        name = m[1] if m else None
        known = []
        if name in wanted:
            how, kind, of = made[name]
            n = number(name, kind)
            if how == "known":
                known = [f"  {n} = ptrtoint {kind} {name} to i64"]
            elif how == "number":
                out.append(f"  {n} = add i64 {of}, 0")
            elif how == "place":
                base, size, width, at = of
                count += 1
                t = f"%rt.o.{count}"
                if re.fullmatch(r"-?\d+", at):
                    by = str(int(at) * size)
                else:
                    by = at
                    if width != "i64":
                        out.append(f"  {t}.w = sext {width} {at} to i64")
                        by = f"{t}.w"
                    if size != 1:
                        out.append(f"  {t} = mul i64 {by}, {size}")
                        by = t
                out.append(f"  {n} = add i64 {number(base, kind)}, {by}")
            elif how == "phi":
                out.append(f"  {n} = phi i64 " + ", ".join(f"[ {number(v, kind)}, {b} ]" for v, b in of))
            else:
                out.append(f"  {n} = select i1 {of[0]}, i64 {number(of[1], kind)}, i64 {number(of[2], kind)}")
            if name in gone:
                continue
        # What is left are uses.
        if c := re.fullmatch(rf"  (%{NAME}) = ptrtoint ({POINTER}) (%{NAME}) to i64", line):
            if c[3] in gone:
                line = f"  {c[1]} = add i64 {number(c[3], c[2])}, 0"
        elif c := re.fullmatch(rf"  (%{NAME}) = icmp (\w+) ({POINTER}) ([^,]+), ([^,]+)", line):
            if c[4] in gone or c[5] in gone:
                for v in c[4], c[5]:
                    if v in made and v not in wanted:
                        refuse("a comparison this does not know", line)
                line = f"  {c[1]} = icmp {c[2]} i64 {number(c[4], c[3])}, {number(c[5], c[3])}"
        else:
            for kind, value in dict.fromkeys(re.findall(rf"({POINTER})(?: [a-z][a-z ()0-9]*)? (%{NAME})", line)):
                if value in gone:
                    count += 1
                    out.append(f"  %rt.p.{count} = inttoptr i64 {number(value, kind)} to {kind}")
                    line = re.sub(rf"{re.escape(value)}(?![-a-zA-Z$._0-9])", f"%rt.p.{count}", line)
        out += [line, *known]
    for kind, value in nils.items():
        if isinstance(kind, tuple):
            # Through a 0 that llc does not see through, or it makes an expression.
            start += [
                f"  {value}.0 = call i32 @llvm.ctlz.i32(i32 -1, i1 false)",
                f"  {value}.1 = zext i32 {value}.0 to i64",
                f"  {value}.2 = getelementptr i8, {kind[0]} {kind[1]}, i64 {value}.1",
                f"  {value} = ptrtoint {kind[0]} {value}.2 to i64",
            ]
        else:
            start += [f"  {value}.p = getelementptr i8, {kind} null, i64 0", f"  {value} = ptrtoint {kind} {value}.p to i64"]
    for kind, value in re.findall(rf"({POINTER}) (%{NAME})", head):
        if value in wanted:
            start.append(f"  {number(value, kind)} = ptrtoint {kind} {value} to i64")
    k = 1 if re.match(rf"{NAME}:", out[0]) else 0
    text = "\n".join(out)
    for name in gone:
        if re.search(rf"{re.escape(name)}(?![-a-zA-Z$._0-9])", text):
            refuse(f"{name} is still used", next(l for l in out if re.search(rf"{re.escape(name)}(?![-a-zA-Z$._0-9])", l)))
    return [head] + out[:k] + start + out[k:]


def plain(text):
    """No constant expressions, which Mesa does not read: a place within a table as
    an instruction, and a comparison with null as one of numbers, since llc makes
    an expression of null's. The number is not 0: to Mesa that is the address of
    the first local, and null's is another."""
    inside = rf"getelementptr (?:inbounds |nuw |nusw )*\((i8|\[\d+ x i\d+\]), ptr addrspace\(2\) (@{NAME}), i64 (-?\d+)\)"

    def change(head, lines):
        used, out = {}, []
        for line in lines:
            line = re.sub(inside, lambda m: used.setdefault(m.groups(), f"%rt.at.{len(used)}"), line)
            if m := re.fullmatch(rf"  (%{NAME}) = icmp (eq|ne) (ptr(?: addrspace\(\d\))?) (%{NAME}), null", line):
                n = f"%rt.null.{len(out)}"
                out.append(f"  {n}.a = ptrtoint {m[3]} {m[4]} to i64")
                out.append(f"  {n}.b = getelementptr i8, {m[3]} null, i64 0")
                out.append(f"  {n}.c = ptrtoint {m[3]} {n}.b to i64")
                line = f"  {m[1]} = icmp {m[2]} i64 {n}.a, {n}.c"
            out.append(line)
        start = [f"  {name} = getelementptr {kind}, {G2} {table}, i64 {at}" for (kind, table, at), name in used.items()]
        k = 1 if re.match(rf"{NAME}:", out[0]) else 0
        return [head] + out[:k] + start + out[k:]

    text = functions(text, change)
    for line in text.split("\n"):
        if re.search(r"(inttoptr|ptrtoint|getelementptr|addrspacecast)[a-z ]* \(", line):
            refuse("a constant expression is left", line)
    return text


tool, source, target = sys.argv[1:]
text = nulls(open(source).read())
text = opt(tool, tables(divided(text)), f"always-inline,globaldce,function({INFER})")
# The inliner's own marks of where a local lives; nothing needs them.
text = re.sub(r"(?m)^  call void @llvm\.lifetime\..*\n", "", text)
if "alwaysinline" in "".join(l for l in text.split("\n") if l.startswith("define")):
    refuse("a function was not inlined")
if re.search(r"(?m)^  store ptr addrspace\(\d\) [^,]+, ptr addrspace\(\d\)", text):
    refuse("a pointer is written to global memory")
ROUND = 0
while True:
    ROUND += 1
    text, found = loaded(text)
    if not found:
        break
    text = opt(tool, text, f"function({INFER})")
text = settle(nulls(text))
text = nulls(opt(tool, text, "function(sroa,early-cse,dce,lower-switch),strip-dead-prototypes"))
if "addrspace(4)" in text:
    refuse("a generic pointer is left", next(l for l in text.split("\n") if "addrspace(4)" in l))
text = opt(tool, numbers(plain(text)), "function(dce)")
if re.search(rf"= (phi|select i1 [^,]+,) ptr", text):
    refuse("a pointer is chosen by a branch", re.search(rf".*= (phi|select i1 [^,]+,) ptr.*", text)[0])
open(target, "w").write(text)

#!/usr/bin/env python3
"""Makes Vulkan's shaders of a kernel module that `definite.py` has been over.

    vulkan.py <opt> <in.ll> <out.vk> [directory for each shader by itself]

Vulkan takes SPIR-V too, but a shader's, which LLVM's back end does not make of
kernels. What a shader cannot have, and what becomes of it:

- pointers that are worked out. Those to global memory are numbers already, and
  become a pointer (`PhysicalStorageBuffer`) for one read or write. The locals of
  a kernel are one array of words, and an address in it is a number as well; the
  constant tables are another.
- branches in any order. LLVM structures them (`structurizecfg`), and this says
  where each `if` and each loop ends, as a shader has to.
- arguments. There are three, the same for every kernel, and they are push
  constants.

Each kernel becomes a module of its own, since a driver reads all of a module for
one of its kernels. The result is a list of them: a name's length and the name, a
length in words and the words, all as 32-bit little-endian numbers.

It knows the instructions that the kernels use, and stops at any other.
"""

import re
import struct
import subprocess
import sys

NAME = r'(?:"[^"]*"|[-a-zA-Z$._0-9]+)'
# Items in a group. Which items share one is nothing to the kernels.
GROUP = 64
# LLVM's passes that leave every `if` with one end and every loop with one way out.
STRUCTURE = "lower-switch,mergereturn,fix-irreducible,unify-loop-exits,structurizecfg,early-cse,dce,verify"
FLAGS = re.compile(r"(?<![^ (])(?:nuw|nsw|exact|disjoint|inbounds|nneg|samesign|nusw|tail|noundef|volatile) ")

# SPIR-V, chapter 3.
(PHYSICAL_STORAGE_BUFFER, FUNCTION, PRIVATE, INPUT, PUSH_CONSTANT) = (5349, 7, 6, 1, 9)
OP = {
    "Undef": 1, "ExtInstImport": 11, "ExtInst": 12, "MemoryModel": 14, "EntryPoint": 15, "ExecutionMode": 16,
    "Capability": 17, "TypeVoid": 19, "TypeBool": 20, "TypeInt": 21, "TypeFloat": 22, "TypeVector": 23, "TypeArray": 28,
    "TypeStruct": 30, "TypePointer": 32, "TypeFunction": 33, "ConstantTrue": 41, "ConstantFalse": 42, "Constant": 43,
    "ConstantComposite": 44, "ConstantNull": 46, "Function": 54, "FunctionEnd": 56, "Variable": 59, "Load": 61,
    "Store": 62, "AccessChain": 65, "Decorate": 71, "MemberDecorate": 72, "VectorShuffle": 79, "CompositeConstruct": 80,
    "CompositeExtract": 81, "CompositeInsert": 82, "ConvertFToU": 109, "ConvertFToS": 110, "ConvertSToF": 111,
    "ConvertUToF": 112, "UConvert": 113, "SConvert": 114, "ConvertUToPtr": 120, "Bitcast": 124, "FNegate": 127,
    "IAdd": 128, "FAdd": 129, "ISub": 130, "FSub": 131, "IMul": 132, "FMul": 133, "UDiv": 134, "SDiv": 135, "FDiv": 136,
    "UMod": 137, "SRem": 138, "LogicalEqual": 164, "LogicalNotEqual": 165, "LogicalOr": 166, "LogicalAnd": 167,
    "LogicalNot": 168, "Select": 169, "IEqual": 170, "INotEqual": 171, "UGreaterThan": 172, "SGreaterThan": 173,
    "UGreaterThanEqual": 174, "SGreaterThanEqual": 175, "ULessThan": 176, "SLessThan": 177, "ULessThanEqual": 178,
    "SLessThanEqual": 179, "FOrdEqual": 180, "FUnordEqual": 181, "FOrdNotEqual": 182, "FUnordNotEqual": 183,
    "FOrdLessThan": 184, "FUnordLessThan": 185, "FOrdGreaterThan": 186, "FUnordGreaterThan": 187,
    "FOrdLessThanEqual": 188, "FUnordLessThanEqual": 189, "FOrdGreaterThanEqual": 190, "FUnordGreaterThanEqual": 191,
    "ShiftRightLogical": 194, "ShiftRightArithmetic": 195, "ShiftLeftLogical": 196, "BitwiseOr": 197, "BitwiseXor": 198,
    "BitwiseAnd": 199, "BitCount": 205, "AtomicLoad": 227, "AtomicStore": 228, "AtomicExchange": 229,
    "AtomicIAdd": 234, "AtomicISub": 235, "AtomicSMin": 236, "AtomicUMin": 237, "AtomicSMax": 238, "AtomicUMax": 239,
    "AtomicAnd": 240, "AtomicOr": 241, "AtomicXor": 242, "Phi": 245, "LoopMerge": 246, "SelectionMerge": 247,
    "Label": 248, "Branch": 249, "BranchConditional": 250, "Return": 253, "Unreachable": 255,
}
INTEGERS = {
    "add": "IAdd", "sub": "ISub", "mul": "IMul", "udiv": "UDiv", "sdiv": "SDiv", "urem": "UMod", "srem": "SRem",
    "shl": "ShiftLeftLogical", "lshr": "ShiftRightLogical", "ashr": "ShiftRightArithmetic", "and": "BitwiseAnd",
    "or": "BitwiseOr", "xor": "BitwiseXor",
}
LOGIC = {"and": "LogicalAnd", "or": "LogicalOr", "xor": "LogicalNotEqual"}
FLOATS = {"fadd": "FAdd", "fsub": "FSub", "fmul": "FMul", "fdiv": "FDiv"}
ICMP = {
    "eq": "IEqual", "ne": "INotEqual", "ugt": "UGreaterThan", "uge": "UGreaterThanEqual", "ult": "ULessThan",
    "ule": "ULessThanEqual", "sgt": "SGreaterThan", "sge": "SGreaterThanEqual", "slt": "SLessThan", "sle": "SLessThanEqual",
}
FCMP = {"eq": "Equal", "ne": "NotEqual", "gt": "GreaterThan", "ge": "GreaterThanEqual", "lt": "LessThan", "le": "LessThanEqual"}
ATOMICS = {
    "add": "IAdd", "sub": "ISub", "xchg": "Exchange", "umax": "UMax", "umin": "UMin", "max": "SMax", "min": "SMin",
    "and": "And", "or": "Or", "xor": "Xor",
}
# GLSL.std.450.
FABS, SABS, UMIN, SMIN, UMAX, SMAX, FIND_LSB, FIND_UMSB, NMIN, NMAX = 4, 5, 38, 39, 41, 42, 73, 75, 79, 80


def refuse(why, line=""):
    sys.exit(f"vulkan.py: {why}\n    {str(line).strip()[:300]}")


# Types are what LLVM calls them, without its pointers: "i32", "float", ("<>", 4, "i8").
def a_type(text):
    """The type that `text` begins with, and what follows it."""
    if m := re.match(r"ptr(?: addrspace\((\d)\))?", text):
        return "ptr" + (m[1] or "0"), text[m.end():].lstrip()
    if m := re.match(r"(i\d+|float|void)\b", text):
        return m[1], text[m.end():].lstrip()
    if m := re.match(r"<(\d+) x (i\d+|float)>", text):
        return ("<>", int(m[1]), m[2]), text[m.end():].lstrip()
    if m := re.match(r"\[(\d+) x i8\]", text):
        return ("[]", int(m[1])), text[m.end():].lstrip()
    refuse("a type that this does not know", text)


def scalar(t):
    return t[2] if isinstance(t, tuple) else t


def bits(t):
    """Of one element."""
    t = scalar(t)
    return 32 if t == "float" else 64 if t.startswith("ptr") else int(t[1:])


def lanes(t):
    return t[1] if isinstance(t, tuple) else 1


def operands(text):
    """`text` at its commas, but for those within brackets."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i].strip())
            start = i + 1
    return [*out, text[start:].strip()]


def number_of(t, text):
    """The bits of a number that LLVM has written down."""
    if t != "float":
        return int(text) & (1 << bits(t)) - 1
    # As a double's bits, where its decimals would not be exact.
    number = struct.unpack(">d", bytes.fromhex(text[2:].zfill(16)))[0] if text.startswith("0x") else float(text)
    return struct.unpack("<I", struct.pack("<f", number))[0]


class Block:
    def __init__(self, name):
        self.name, self.phis, self.body, self.goes = name, [], [], None
        # Set by `structure`: where its `if` or its loop ends, and the loop's way back.
        self.merge = self.back = None


def blocks_of(lines):
    """The blocks of a function's body, the first one first."""
    found = {}
    here = None
    for line in lines:
        if line.startswith("}") or not line.strip():
            continue
        if m := re.match(rf"({NAME}):", line):
            here = found[m[1]] = Block(m[1])
            continue
        if here is None:
            here = found["0"] = Block("0")
        line = re.sub(r", ![a-z.]+ !\d+", "", line).strip()
        if m := re.fullmatch(rf"(%{NAME}) = phi (.*)", line):
            t, rest = a_type(m[2])
            pairs = [operands(p) for p in re.findall(r"\[ (.*?) \](?:,|$)", rest)]
            here.phis.append([m[1], t, [(v, b[1:]) for v, b in pairs]])
        elif m := re.fullmatch(rf"br label %({NAME})", line):
            here.goes = [m[1]]
        elif m := re.fullmatch(rf"br i1 (.*), label %({NAME}), label %({NAME})", line):
            here.goes = [m[2], m[3], m[1]] if m[2] != m[3] else [m[2]]
        elif line == "ret void":
            here.goes = []
        elif line == "unreachable":
            here.goes = ["unreachable"]
        else:
            here.body.append(line)
    return found


class Graph:
    """The blocks a function reaches, in an order where each comes after those
    that it depends on, with what dominates what."""

    def __init__(self, blocks, first):
        self.blocks, self.first = blocks, first
        self.work_out()

    def after(self, name):
        goes = self.blocks[name].goes
        return [] if goes == ["unreachable"] else goes[:2]

    def work_out(self):
        order, seen, stack = [], {self.first}, [(self.first, iter(self.after(self.first)))]
        while stack:
            name, rest = stack[-1]
            for n in rest:
                if n not in seen:
                    seen.add(n)
                    stack.append((n, iter(self.after(n))))
                    break
            else:
                order.append(name)
                stack.pop()
        self.order = order[::-1]
        self.at = {n: i for i, n in enumerate(self.order)}
        self.before = {n: [] for n in self.order}
        for n in self.order:
            for a in self.after(n):
                self.before[a].append(n)
        self.dominator = self.closest(self.order, self.before, self.first)

    @staticmethod
    def closest(order, before, first):
        """Cooper, Harvey and Kennedy's: each block's closest dominator."""
        at = {n: i for i, n in enumerate(order)}
        found = {first: first}
        changed = True
        while changed:
            changed = False
            for n in order:
                if n == first:
                    continue
                best = None
                for p in before[n]:
                    if p not in found:
                        continue
                    a, b = p, best
                    while b is not None and a != b:
                        if at[a] > at[b]:
                            a = found[a]
                        else:
                            b = found[b]
                    best = a
                if best is not None and found.get(n) != best:
                    found[n], changed = best, True
        return found

    def dominates(self, a, b):
        while self.at[b] > self.at[a]:
            b = self.dominator[b]
        return a == b

    def ends(self):
        """Where the ways on from each block meet again."""
        exits = [n for n in self.order if not self.after(n)]
        before = {n: list(self.after(n)) for n in self.order}
        before["exit"] = []
        for n in exits:
            before[n] = ["exit"]
        # The same, from the end: over the graph with every edge turned round.
        turned = {n: [] for n in before}
        for n, to in before.items():
            for t in to:
                turned[t].append(n)
        order, seen, stack = [], {"exit"}, [("exit", iter(turned["exit"]))]
        while stack:
            name, rest = stack[-1]
            for n in rest:
                if n not in seen:
                    seen.add(n)
                    stack.append((n, iter(turned[n])))
                    break
            else:
                order.append(name)
                stack.pop()
        return self.closest(order[::-1], before, "exit")


def structure(blocks, first):
    """Marks the end of each `if` and of each loop, each a block of its own."""
    graph = Graph(blocks, first)
    for name in set(blocks) - set(graph.order):
        del blocks[name]
    for b in blocks.values():
        for phi in b.phis:
            phi[2] = [(v, p) for v, p in phi[2] if p in graph.at]
    count = 0

    def new(what):
        nonlocal count
        count += 1
        name = f"rt.{what}.{count}"
        blocks[name] = Block(name)
        return blocks[name]

    def between(froms, to, what):
        """A new block that `froms` go to instead of `to`, and that goes there."""
        middle = new(what)
        middle.goes = [to]
        for f in froms:
            goes = blocks[f].goes
            goes[:2] = [middle.name if g == to else g for g in goes[:2]]
        for phi in blocks[to].phis:
            moved = [(v, p) for v, p in phi[2] if p in froms]
            stay = [(v, p) for v, p in phi[2] if p not in froms]
            if len({v for v, _ in moved}) == 1:
                value = moved[0][0]
            else:
                value = f"{phi[0].rstrip(chr(34))}.{middle.name}" + ('"' if phi[0].endswith('"') else "")
                middle.phis.append([value, phi[1], moved])
            phi[2] = [*stay, (value, middle.name)]
        return middle.name

    # Loops: a block of its own for the way back and one for the way out, and the
    # head apart from what it does.
    loops = [(n, h) for n in graph.order for h in graph.after(n) if graph.at[h] <= graph.at[n]]
    if len({h for _, h in loops}) != len(loops):
        refuse("a loop with two ways back")
    heads = {}
    for latch, head in loops:
        if not graph.dominates(head, latch):
            refuse("a loop with two ways in", head)
        inside = {head, latch}
        look = [latch] if latch != head else []
        while look:
            for p in graph.before[look.pop()]:
                if p not in inside:
                    inside.add(p)
                    look.append(p)
        outs = [(n, a) for n in inside for a in graph.after(n) if a not in inside]
        if len(outs) != 1 or outs[0][0] != latch:
            refuse(f"a loop that is left from elsewhere than its end: {outs}", head)
        heads[head] = (latch, outs[0][1])
    for head, (latch, out) in heads.items():
        merge = between([latch], out, "out")
        back = between([latch], head, "back")
        rest = new("in")
        h = blocks[head]
        rest.body, rest.goes, h.body, h.goes = h.body, h.goes, [], [rest.name]
        for a in rest.goes[:2]:
            for phi in blocks[a].phis if a in blocks else ():
                phi[2] = [(v, rest.name if p == head else p) for v, p in phi[2]]
        h.merge, h.back = merge, back

    # Each `if`, the innermost first: the end is where its two ways meet.
    graph = Graph(blocks, first)
    ends = graph.ends()
    taken = {b.merge for b in blocks.values() if b.merge} | {b.back for b in blocks.values() if b.back}
    depth = {}
    for n in graph.order:
        depth[n] = 0 if n == first else depth[graph.dominator[n]] + 1
    dominated = dict(graph.dominator)
    at = dict(graph.at)

    def under(a, b):
        while b != a and b != first:
            b = dominated[b]
        return a == b

    for name in sorted(graph.order, key=lambda n: (-depth[n], -at[n])):
        b = blocks[name]
        goes = b.goes[:2]
        if len(goes) < 2 or any(g in taken and (blocks[g].name.startswith(("rt.out.", "rt.back."))) for g in goes):
            # (The end of a loop: on, or back. Neither needs an end of its own.)
            continue
        end = ends[name]
        if end == "exit":
            refuse("an `if` whose ways do not meet", name)
        froms = [p for p in blocks if end in blocks[p].goes[:2] and under(name, p)]
        others = [p for p in blocks if end in blocks[p].goes[:2] and p not in froms]
        if others or end in taken or blocks[end].merge or not froms:
            end = between(froms, end, "end")
            dominated[end] = name
        taken.add(end)
        b.merge = end
    return Graph(blocks, first).order


class Module:
    """One kernel's SPIR-V."""

    def __init__(self, name, tables):
        self.name, self.tables = name, tables
        self.last = 0
        self.types, self.globals, self.decorations, self.code = {}, [], [], []
        self.constants, self.values, self.labels = {}, {}, {}
        # The names that were used, and those that were made: to be the same.
        self.asked, self.told = set(), set()
        self.std = self.new()

    def new(self):
        self.last += 1
        return self.last

    @staticmethod
    def words(op, *args):
        return [(len(args) + 1) << 16 | OP[op], *args]

    @staticmethod
    def string(text):
        data = text.encode() + b"\0"
        data += b"\0" * (-len(data) % 4)
        return list(struct.unpack(f"<{len(data) // 4}I", data))

    def put(self, op, *args):
        self.code += self.words(op, *args)

    def make(self, op, t, *args):
        """An instruction with a result of type `t`."""
        found = self.new()
        self.put(op, self.type(t), found, *args)
        return found

    def glsl(self, what, t, *args):
        return self.make("ExtInst", t, self.std, what, *args)

    def type(self, t):
        if t in self.types:
            return self.types[t]
        if isinstance(t, str) and t.startswith("ptr"):
            return self.type("i64")
        if t == "void":
            made = ("TypeVoid",)
        elif t == "i1":
            made = ("TypeBool",)
        elif t == "float":
            made = ("TypeFloat", 32)
        elif isinstance(t, str):
            if t not in ("i8", "i16", "i32", "i64"):
                refuse(f"an integer of an odd width, {t}")
            made = ("TypeInt", int(t[1:]), 0)
        elif t[0] == "<>":
            made = ("TypeVector", self.type(t[2]), t[1])
        elif t[0] == "words":
            made = ("TypeArray", self.type("i32"), self.constant("i32", t[1]))
        elif t[0] == "to":
            made = ("TypePointer", t[1], self.type(t[2]))
        elif t[0] == "struct":
            made = ("TypeStruct", *(self.type(m) for m in t[1]))
        elif t[0] == "function":
            made = ("TypeFunction", self.type("void"))
        else:
            refuse("a type that a shader does not have", t)
        found = self.types[t] = self.new()
        self.globals += self.words(made[0], found, *made[1:])
        return found

    def constant(self, t, value):
        """A number of an integer type, or the bits of a float."""
        if t.startswith("ptr"):
            t = "i64"
        width = bits(t)
        value &= (1 << width) - 1
        key = (t, value)
        if key not in self.constants:
            kind, found = self.type(t), self.new()
            if t == "i1":
                self.globals += self.words("ConstantTrue" if value else "ConstantFalse", kind, found)
            else:
                rest = [value & 0xFFFFFFFF, value >> 32] if width == 64 else [value]
                self.globals += self.words("Constant", kind, found, *rest)
            self.constants[key] = found
        return self.constants[key]

    def undefined(self, t):
        key = (t, "undefined")
        if key not in self.constants:
            kind, found = self.type(t), self.new()
            # Any value will do, so one that is the same each time.
            self.globals += self.words("ConstantNull", kind, found)
            self.constants[key] = found
        return self.constants[key]

    def value(self, t, text):
        """What `text` stands for, as LLVM writes an operand."""
        if text.startswith("%"):
            self.asked.add(text)
            if text not in self.values:
                self.values[text] = self.new()
            return self.values[text]
        if text in ("undef", "poison", "zeroinitializer"):
            return self.undefined(t)
        if isinstance(t, tuple):
            if m := re.fullmatch(r"splat \((.*)\)", text):
                each = [m[1]] * t[1]
            else:
                each = operands(text[1:-1])
            parts = [self.value(*a_type(e)) for e in each]
            key = (t, tuple(parts))
            if key not in self.constants:
                kind, found = self.type(t), self.new()
                self.globals += self.words("ConstantComposite", kind, found, *parts)
                self.constants[key] = found
            return self.constants[key]
        if t.startswith("ptr"):
            return self.constant("i64", self.known(t, text))
        if t == "i1":
            return self.constant("i1", {"true": 1, "false": 0}[text])
        return self.constant(t, self.known(t, text))

    def known(self, t, text):
        """A constant, which may be worked out from the address of a table."""
        if text == "null":
            return 0
        if text in self.tables:
            return self.tables[text]
        if m := re.fullmatch(r"(?:ptrtoint|inttoptr) \((.*) to [^()]*(?:\(\d\))?\)", text):
            return self.known(*a_type(m[1]))
        if m := re.fullmatch(r"getelementptr (?:inbounds |nuw |nusw )*\(i8, (.*)\)", text):
            base, by = (self.known(*a_type(x)) for x in operands(m[1]))
            return base + by
        if m := re.fullmatch(r"(add|sub) (?:nuw |nsw )*\((.*)\)", text):
            a, b = (self.known(*a_type(x)) for x in operands(m[2]))
            return a + b if m[1] == "add" else a - b
        if t == "float" and re.match(r"-?\d+\.|0x", text) or re.fullmatch(r"-?\d+", text):
            return number_of(t, text)
        refuse("a constant that this does not know", text)

    # ---- memory

    def word_at(self, array, address, offset=0):
        """A pointer to the word at an address of the locals or the tables."""
        if offset:
            address = self.make("IAdd", "i64", address, self.constant("i64", offset))
        index = self.make("UConvert", "i32", address)
        index = self.make("ShiftRightLogical", "i32", index, self.constant("i32", 2))
        kind, variable = array
        found = self.new()
        self.put("AccessChain", self.type(("to", kind, "i32")), found, variable, index)
        return found

    def shift_of(self, address):
        low = self.make("UConvert", "i32", address)
        low = self.make("BitwiseAnd", "i32", low, self.constant("i32", 3))
        return self.make("ShiftLeftLogical", "i32", low, self.constant("i32", 3))

    def load_words(self, array, address, size, align):
        """An unsigned number of `size` bytes from an array of words."""
        if size == 8:
            low = self.load_words(array, address, 4, align)
            high = self.load_words(array, self.make("IAdd", "i64", address, self.constant("i64", 4)), 4, align)
            pair = self.make("CompositeConstruct", ("<>", 2, "i32"), low, high)
            return self.make("Bitcast", "i64", pair)
        if align < size:
            half = f"i{size * 4}"
            low = self.load_words(array, address, size // 2, align)
            high = self.load_words(array, self.make("IAdd", "i64", address, self.constant("i64", size // 2)), size // 2, align)
            whole = f"i{size * 8}"
            low, high = (self.make("UConvert", whole, v) for v in (low, high))
            high = self.make("ShiftLeftLogical", whole, high, self.constant("i32", size * 4))
            return self.make("BitwiseOr", whole, low, high)
        word = self.make("Load", "i32", self.word_at(array, address))
        if size == 4:
            return word
        return self.make("UConvert", f"i{size * 8}", self.make("ShiftRightLogical", "i32", word, self.shift_of(address)))

    def store_words(self, array, address, value, size, align):
        if size == 8:
            pair = self.make("Bitcast", ("<>", 2, "i32"), value)
            for i in 0, 1:
                at = self.make("IAdd", "i64", address, self.constant("i64", 4 * i)) if i else address
                self.store_words(array, at, self.make("CompositeExtract", "i32", pair, i), 4, align)
        elif align < size:
            whole, half = f"i{size * 8}", f"i{size * 4}"
            self.store_words(array, address, self.make("UConvert", half, value), size // 2, align)
            high = self.make("ShiftRightLogical", whole, value, self.constant("i32", size * 4))
            at = self.make("IAdd", "i64", address, self.constant("i64", size // 2))
            self.store_words(array, at, self.make("UConvert", half, high), size // 2, align)
        elif size == 4:
            self.put("Store", self.word_at(array, address), value)
        else:
            at, shift = self.word_at(array, address), self.shift_of(address)
            mask = self.make("ShiftLeftLogical", "i32", self.constant("i32", (1 << size * 8) - 1), shift)
            rest = self.make("BitwiseAnd", "i32", self.make("Load", "i32", at), self.make("BitwiseXor", "i32", mask, self.constant("i32", -1)))
            new = self.make("ShiftLeftLogical", "i32", self.make("UConvert", "i32", value), shift)
            self.put("Store", at, self.make("BitwiseOr", "i32", rest, new))

    def pointer(self, address, t):
        found = self.new()
        self.put("ConvertUToPtr", self.type(("to", PHYSICAL_STORAGE_BUFFER, t)), found, address)
        return found

    def load(self, space, address, t, align):
        size = bits(t) // 8 * lanes(t)
        if space == "ptr1":
            unit = min(align, bits(t) // 8)
            if unit * 8 == bits(t):
                return self.make("Load", t, self.pointer(address, "i64" if t.startswith("ptr") else t) if isinstance(t, str) else self.pointer(address, t), 2, align)
            if size // unit > 4:
                return self.whole(t, self.load_bytes_apart(address, size, align))
            parts = self.make("Load", ("<>", size // unit, f"i{unit * 8}"), self.pointer(address, ("<>", size // unit, f"i{unit * 8}")), 2, align)
            return self.make("Bitcast", t, parts)
        array = self.locals if space == "ptr0" else self.table
        if lanes(t) > 1:
            each = bits(t) // 8
            parts = []
            for i in range(lanes(t)):
                at = self.make("IAdd", "i64", address, self.constant("i64", i * each)) if i else address
                parts.append(self.load_words(array, at, each, min(align, each)))
            return self.make("CompositeConstruct", t, *parts)
        return self.whole(t, self.load_words(array, address, size, min(align, 4)))

    def whole(self, t, number):
        return self.make("Bitcast", t, number) if t == "float" else number

    def load_bytes_apart(self, address, size, align):
        """Eight bytes that are less aligned than two."""
        if size != 8:
            refuse("a read this does not know")
        halves = []
        for i in 0, 4:
            at = self.make("IAdd", "i64", address, self.constant("i64", i)) if i else address
            halves.append(self.load("ptr1", at, "i32", align))
        return self.make("Bitcast", "i64", self.make("CompositeConstruct", ("<>", 2, "i32"), *halves))

    def store(self, space, address, value, t, align):
        size = bits(t) // 8 * lanes(t)
        if space == "ptr1":
            unit = min(align, bits(t) // 8)
            if unit * 8 == bits(t):
                self.put("Store", self.pointer(address, "i64" if isinstance(t, str) and t.startswith("ptr") else t), value, 2, align)
            elif size // unit > 4:
                pair = self.make("Bitcast", ("<>", 2, "i32"), value)
                for i in 0, 1:
                    at = self.make("IAdd", "i64", address, self.constant("i64", 4)) if i else address
                    self.store("ptr1", at, self.make("CompositeExtract", "i32", pair, i), "i32", align)
            else:
                kind = ("<>", size // unit, f"i{unit * 8}")
                self.put("Store", self.pointer(address, kind), self.make("Bitcast", kind, value), 2, align)
            return
        if space != "ptr0":
            refuse("a table is written")
        if lanes(t) > 1:
            each = bits(t) // 8
            for i in range(lanes(t)):
                at = self.make("IAdd", "i64", address, self.constant("i64", i * each)) if i else address
                self.store_words(self.locals, at, self.make("CompositeExtract", t[2], value, i), each, min(align, each))
            return
        if t == "float":
            value = self.make("Bitcast", "i32", value)
        self.store_words(self.locals, address, value, size, min(align, 4))

    def fill(self, to, length, align, value):
        """Writes `value(offset, unit)` over `length` bytes: a loop if they are many."""
        unit = min(align, 4)
        many = length // unit
        kind = f"i{unit * 8}"
        space, address = to
        done = 0
        if many > 16:
            head, body, back, out = (self.new() for _ in range(4))
            i, following = self.new(), self.new()
            self.put("Branch", head)
            self.put("Label", head)
            self.put("Phi", self.type("i64"), i, self.constant("i64", 0), self.block, following, back)
            self.put("LoopMerge", out, back, 0)
            self.put("Branch", body)
            self.put("Label", body)
            self.store(space, self.make("IAdd", "i64", address, i), value(i, unit), kind, unit)
            self.put("Branch", back)
            self.put("Label", back)
            self.put("IAdd", self.type("i64"), following, i, self.constant("i64", unit))
            more = self.make("ULessThan", "i1", following, self.constant("i64", many * unit))
            self.put("BranchConditional", more, head, out)
            self.put("Label", out)
            self.block = out
            done = many * unit
        while done < length:
            while done + unit > length:
                unit //= 2
            at = self.constant("i64", done)
            self.store(space, self.make("IAdd", "i64", address, at), value(at, unit), f"i{unit * 8}", unit)
            done += unit

    # ---- instructions

    def compare(self, how, a, b):
        return self.make(how, "i1", a, b)

    def call(self, name, t, args):
        """LLVM's own functions, and the one of OpenCL's that the kernels call."""
        v = [self.value(*a) for a in args]
        k = lambda n: self.constant(t, n)
        if name == "_Z13get_global_idj":
            index = self.make("Load", ("<>", 3, "i32"), self.item)
            return self.make("UConvert", "i64", self.make("CompositeExtract", "i32", index, 0))
        what = name.split(".")[1]
        if what in ("umin", "umax", "smin", "smax"):
            if t == "i32":
                return self.glsl({"umin": UMIN, "umax": UMAX, "smin": SMIN, "smax": SMAX}[what], t, *v[:2])
            first = self.compare({"umin": "ULessThan", "umax": "UGreaterThan", "smin": "SLessThan", "smax": "SGreaterThan"}[what], *v[:2])
            return self.make("Select", t, first, *v[:2])
        if what == "abs":
            if t == "i32":
                return self.glsl(SABS, t, v[0])
            return self.make("Select", t, self.compare("SLessThan", v[0], k(0)), self.make("ISub", t, k(0), v[0]), v[0])
        if what == "ctlz" and t == "i32":
            return self.make("ISub", t, k(31), self.glsl(FIND_UMSB, t, v[0]))
        if what == "cttz" and t == "i32":
            # None is -1, which as an unsigned number is above 32.
            return self.glsl(UMIN, t, self.glsl(FIND_LSB, t, v[0]), k(32))
        if what == "cttz" and t == "i64":
            pair = self.make("Bitcast", ("<>", 2, "i32"), v[0])
            c = lambda n: self.constant("i32", n)
            low, high = (self.glsl(UMIN, "i32", self.glsl(FIND_LSB, "i32", self.make("CompositeExtract", "i32", pair, i)), c(32)) for i in (0, 1))
            none = self.compare("IEqual", low, c(32))
            return self.make("UConvert", t, self.make("Select", "i32", none, self.make("IAdd", "i32", high, c(32)), low))
        if what == "ctpop" and t == "i32":
            return self.make("BitCount", t, v[0])
        if name.startswith("llvm.uadd.sat"):
            total = self.make("IAdd", t, *v)
            return self.make("Select", t, self.compare("ULessThan", total, v[0]), k(-1), total)
        if name.startswith("llvm.usub.sat"):
            return self.make("Select", t, self.compare("ULessThan", *v), k(0), self.make("ISub", t, *v))
        if what == "fabs":
            return self.glsl(FABS, t, v[0])
        if what in ("minnum", "maxnum"):
            return self.glsl(NMIN if what == "minnum" else NMAX, t, *v)
        if what in ("fptosi", "fptoui"):
            # Past either end it is that end, and no number is 0.
            signed = what == "fptosi"
            low, high = (-(1 << bits(t) - 1), (1 << bits(t) - 1) - 1) if signed else (0, (1 << bits(t)) - 1)
            f = lambda n: self.value("float", repr(float(n)))
            inside = self.make("LogicalAnd", "i1", self.compare("FOrdGreaterThan", v[0], f(low if signed else -1)), self.compare("FOrdLessThan", v[0], f(high + 1)))
            number = self.make("Select", "float", inside, v[0], f(0))
            number = self.make("ConvertFToS" if signed else "ConvertFToU", "i32", number)
            if t != "i32":
                number = self.make("UConvert", t, number)
            number = self.make("Select", t, self.compare("FOrdGreaterThanEqual", v[0], f(high + 1)), k(high), number)
            if signed:
                number = self.make("Select", t, self.compare("FOrdLessThanEqual", v[0], f(low)), k(low), number)
            return number
        refuse("a function that this does not know", name)

    def instruction(self, line):
        m = re.match(rf"(%{NAME}) = (.*)", line)
        name, what = (m[1], m[2]) if m else (None, line)
        whole = what
        what = FLAGS.sub("", what)
        op, _, rest = what.partition(" ")
        found = self.compute(op, rest, whole)
        if name:
            if name in self.values:
                # A phi of a loop has named it already, before it was there.
                self.renamed[self.values[name]] = found
            self.values[name] = found
            self.told.add(name)

    def compute(self, op, rest, line):
        if op in INTEGERS or op in FLOATS:
            t, rest = a_type(rest)
            a, b = (self.value(t, x) for x in operands(rest))
            if op in FLOATS:
                found = self.make(FLOATS[op], t, a, b)
                # As written, never made into one with another: that rounds once.
                self.decorations += self.words("Decorate", found, 42)
                return found
            if scalar(t) == "i1":
                return self.make(LOGIC.get(op) or refuse("arithmetic on a truth", line), t, a, b)
            return self.make(INTEGERS[op], t, a, b)
        if op == "icmp":
            how, rest = rest.split(" ", 1)
            t, rest = a_type(rest)
            a, b = (self.value(t, x) for x in operands(rest))
            if t == "i1":
                return self.make({"eq": "LogicalEqual", "ne": "LogicalNotEqual"}.get(how) or refuse("truths in order", line), "i1", a, b)
            return self.make(ICMP[how], ("<>", t[1], "i1") if isinstance(t, tuple) else "i1", a, b)
        if op == "fcmp":
            how, rest = rest.split(" ", 1)
            t, rest = a_type(rest)
            a, b = (self.value(t, x) for x in operands(rest))
            if how[1:] not in FCMP or how[0] not in "ou":
                refuse("a comparison that this does not know", line)
            return self.make(("FOrd" if how[0] == "o" else "FUnord") + FCMP[how[1:]], "i1", a, b)
        if op == "fneg":
            t, rest = a_type(rest)
            return self.make("FNegate", t, self.value(t, rest))
        if op == "select":
            c, a, b = (a_type(x) for x in operands(rest))
            return self.make("Select", a[0], self.value(*c), self.value(*a), self.value(*b))
        if op in ("zext", "sext", "trunc", "bitcast", "uitofp", "sitofp", "fptosi", "fptoui", "ptrtoint", "inttoptr"):
            t, rest = a_type(rest)
            v, to = re.fullmatch(r"(.*) to (.*)", rest).groups()
            to, v = a_type(to)[0], self.value(t, v)
            if op in ("ptrtoint", "inttoptr"):
                return v if bits(t) == bits(to) == 64 else refuse("an address of another width", line)
            if op == "bitcast":
                return self.make("Bitcast", to, v)
            if scalar(t) == "i1":
                if isinstance(t, tuple):
                    refuse("a row of truths", line)
                one = {"zext": 1, "sext": -1}.get(op)
                if op == "uitofp":
                    return self.make("Select", to, v, self.value("float", "1.0"), self.value("float", "0.0"))
                return self.make("Select", to, v, self.constant(to, one), self.constant(to, 0))
            if op == "trunc" and to == "i1":
                return self.compare("INotEqual", self.make("BitwiseAnd", t, v, self.constant(t, 1)), self.constant(t, 0))
            return self.make({
                "zext": "UConvert", "trunc": "UConvert", "sext": "SConvert", "uitofp": "ConvertUToF", "sitofp": "ConvertSToF",
                "fptosi": "ConvertFToS", "fptoui": "ConvertFToU",
            }[op], to, v)
        if op == "freeze":
            t, rest = a_type(rest)
            return self.value(t, rest)
        if op == "getelementptr":
            unit, base, index = operands(rest)
            unit = a_type(unit)[0]
            size = unit[1] if isinstance(unit, tuple) else bits(unit) // 8
            t, index = a_type(index)
            if re.fullmatch(r"-?\d+", index):
                by = self.constant("i64", int(index) * size)
            else:
                by = self.value(t, index)
                if t != "i64":
                    by = self.make("SConvert", "i64", by)
                if size != 1:
                    by = self.make("IMul", "i64", by, self.constant("i64", size))
            return self.make("IAdd", "i64", self.value(*a_type(base)), by)
        if op == "load":
            atomic = rest.startswith("atomic ")
            parts = operands(rest.removeprefix("atomic "))
            t = a_type(parts[0])[0]
            space, address = a_type(parts[1])
            align = int(re.search(r"align (\d+)", line)[1])
            if atomic:
                address = address.split()[0]
                if t != "i32" or space != "ptr1":
                    refuse("an atomic read this does not know", line)
                return self.make("AtomicLoad", t, self.pointer(self.value(space, address), t), self.constant("i32", 1), self.constant("i32", 0))
            return self.load(space, self.value(space, address), t, align)
        if op == "store":
            atomic = rest.startswith("atomic ")
            parts = operands(rest.removeprefix("atomic "))
            t, v = a_type(parts[0])
            space, address = a_type(parts[1])
            align = int(re.search(r"align (\d+)", line)[1])
            if atomic:
                if t != "i32" or space != "ptr1" or "monotonic" not in address:
                    refuse("an atomic write that this does not know", line)
                at = self.pointer(self.value(space, address.split()[0]), t)
                self.put("AtomicStore", at, self.constant("i32", 1), self.constant("i32", 0), self.value(t, v))
                return None
            self.store(space, self.value(space, address), self.value(t, v), t, align)
            return None
        if op == "atomicrmw":
            how, rest = rest.split(" ", 1)
            at, v = operands(rest)[:2]
            space, address = a_type(at)
            t, v = a_type(v)
            if space != "ptr1" or t != "i32" or "monotonic" not in v:
                refuse("an atomic this does not know", line)
            return self.make(
                "Atomic" + ATOMICS[how], t, self.pointer(self.value(space, address), t), self.constant("i32", 1),
                self.constant("i32", 0), self.value(t, v.split()[0]),
            )
        if op == "call":
            t, rest = a_type(re.sub(r"^(?:spir_func|range\([^)]*\)) ", "", rest))
            m = re.match(rf"@({NAME})\((.*)\)", rest) or refuse("a call that this does not know", line)
            args = []
            for arg in operands(m[2]):
                kind, v = a_type(arg)
                a = re.match(r"align (\d+) ", v)
                args.append((kind, v[a.end():] if a else v, int(a[1]) if a else 1))
            if m[1].startswith(("llvm.memset", "llvm.memcpy")):
                length = int(args[2][1]) if re.fullmatch(r"\d+", args[2][1]) else refuse("a length that is not known", line)
                to = (args[0][0], self.value(*args[0][:2]))
                if m[1].startswith("llvm.memset"):
                    if args[1][1] != "0":
                        refuse("memory is filled with something", line)
                    self.fill(to, length, args[0][2], lambda _, unit: self.constant(f"i{unit * 8}", 0))
                else:
                    space, address = args[1][0], self.value(*args[1][:2])
                    self.fill(to, length, min(args[0][2], args[1][2]), lambda at, unit: self.load(space, self.make("IAdd", "i64", address, at), f"i{unit * 8}", unit))
                return None
            return self.call(m[1], t, [a[:2] for a in args])
        if op == "extractelement":
            v, i = (a_type(x) for x in operands(rest))
            return self.make("CompositeExtract", v[0][2], self.value(*v), int(i[1]))
        if op == "insertelement":
            v, e, i = (a_type(x) for x in operands(rest))
            return self.make("CompositeInsert", v[0], self.value(*e), self.value(*v), int(i[1]))
        if op == "shufflevector":
            a, b, mask = (a_type(x) for x in operands(rest))
            picks = [0] * mask[0][1] if mask[1] == "zeroinitializer" else [int(a_type(x)[1]) for x in operands(mask[1][1:-1])]
            return self.make("VectorShuffle", ("<>", len(picks), a[0][2]), self.value(*a), self.value(*b), *picks)
        refuse("an instruction that this does not know", line)

    def build(self, head, lines, table_words):
        """The whole module, as words."""
        blocks = blocks_of(lines)
        first = next(iter(blocks))
        args = [a_type(a) for a in operands(re.search(r"@[^(]+\((.*)\) *(?:#\d+ )?\{", head)[1])]
        args = [(t, re.search(rf"%{NAME}$", n)[0]) for t, n in args]
        if [t for t, _ in args] != ["ptr1", "i32", "i32"]:
            refuse("a kernel with other arguments", head)

        # The locals. Address 0 is none's: it is the null of locals.
        self.place_of, size = {}, 16
        for b in blocks.values():
            for line in b.body:
                if m := re.search(r"= alloca (.*), align (\d+)$", line):
                    t = a_type(m[1])[0]
                    length = t[1] if t[0] == "[]" else bits(t) // 8 * lanes(t)
                    align = max(int(m[2]), 4)
                    size = (size + align - 1) // align * align
                    self.place_of[line] = size
                    size += length
                elif " = alloca " in line:
                    refuse("a local that this does not know", line)
        order = structure(blocks, first)

        interface = []
        self.item = self.new()
        self.decorations += self.words("Decorate", self.item, 11, 28)
        kind = self.type(("to", INPUT, ("<>", 3, "i32")))
        self.globals += self.words("Variable", kind, self.item, INPUT)
        interface.append(self.item)
        block = ("struct", ("i64", "i32", "i32"))
        self.decorations += self.words("Decorate", self.type(block), 2)
        for i, at in enumerate((0, 8, 12)):
            self.decorations += self.words("MemberDecorate", self.type(block), i, 35, at)
        given = self.new()
        self.globals += self.words("Variable", self.type(("to", PUSH_CONSTANT, block)), given, PUSH_CONSTANT)
        interface.append(given)
        if table_words:
            array = ("words", len(table_words))
            parts = [self.constant("i32", w) for w in table_words]
            whole, variable = self.new(), self.new()
            kind = self.type(array)
            self.globals += self.words("ConstantComposite", kind, whole, *parts)
            kind = self.type(("to", PRIVATE, array))
            self.globals += self.words("Variable", kind, variable, PRIVATE, whole)
            interface.append(variable)
            self.table = (PRIVATE, variable)

        main, kind = self.new(), self.type(("function",))
        self.put("Function", self.type("void"), main, 0, kind)
        self.renamed = {}
        for name in order:
            self.labels[name] = self.new()
        left, patches = {}, []
        for name in order:
            b = blocks[name]
            self.block = self.labels[name]
            self.put("Label", self.block)
            if name == first:
                if b.phis:
                    refuse("a function that begins with a loop", head)
                variable = self.new()
                self.put("Variable", self.type(("to", FUNCTION, ("words", (size + 3) // 4))), variable, FUNCTION)
                self.locals = (FUNCTION, variable)
                for i, (t, arg) in enumerate(args):
                    t = "i64" if t == "ptr1" else t
                    at = self.new()
                    self.put("AccessChain", self.type(("to", PUSH_CONSTANT, t)), at, given, self.constant("i32", i))
                    self.values[arg] = self.make("Load", t, at)
                    self.told.add(arg)
            for to, t, pairs in b.phis:
                found = self.value(t, to)
                self.told.add(to)
                words = [self.type(t), found]
                for v, p in pairs:
                    words += [self.value(t, v), 0]
                    patches.append((len(self.code) + len(words), p))
                self.put("Phi", *words)
            for line in b.body:
                if line in self.place_of:
                    name, found = line.split(" = ", 1)[0], self.constant("i64", self.place_of[line])
                    if name in self.values:
                        self.renamed[self.values[name]] = found
                    self.values[name] = found
                    self.told.add(name)
                    continue
                self.instruction(line)
            left[name] = self.block
            if b.back:
                self.put("LoopMerge", self.labels[b.merge], self.labels[b.back], 0)
            elif b.merge:
                self.put("SelectionMerge", self.labels[b.merge], 0)
            goes = b.goes
            if not goes:
                self.put("Return")
            elif goes == ["unreachable"]:
                self.put("Unreachable")
            elif len(goes) == 1:
                self.put("Branch", self.labels[goes[0]])
            else:
                self.put("BranchConditional", self.value("i1", goes[2]), self.labels[goes[0]], self.labels[goes[1]])
        self.put("FunctionEnd")
        if unknown := self.asked - self.told:
            refuse(f"{unknown} is used and never made", head)
        for at, p in patches:
            self.code[at] = left[p]

        out = []
        # Shader, Int64, Int16, Int8, StorageBuffer16BitAccess,
        # StorageBuffer8BitAccess, PhysicalStorageBufferAddresses.
        for capability in 1, 11, 22, 39, 4433, 4448, 5347:
            out += self.words("Capability", capability)
        out += self.words("ExtInstImport", self.std, *self.string("GLSL.std.450"))
        out += self.words("MemoryModel", 5348, 1)
        out += self.words("EntryPoint", 5, main, *self.string("main"), *interface)
        out += self.words("ExecutionMode", main, 17, GROUP, 1, 1)
        out += self.decorations + self.globals + self.code
        return [0x07230203, 0x00010500, 0, self.last + 1, 0, *self.follow(out)]

    def follow(self, words):
        """`words` with what was named before it was made under its own name."""
        if not self.renamed:
            return words
        out, i = [], 0
        while i < len(words):
            n = words[i] >> 16
            op = words[i] & 0xFFFF
            here = words[i:i + n]
            # Every operand that is an id; numbers in the places of ids are told
            # apart by the instruction.
            for j in ids_of(op, n):
                here[j] = self.renamed.get(here[j], here[j])
            out += here
            i += n
        return out


# Which words of an instruction are ids, for those that are not all ids.
NO_IDS = {OP[n] for n in ("Capability", "MemoryModel", "ExtInstImport")}
ONLY = {OP["EntryPoint"]: (2,), OP["ExecutionMode"]: (1,), OP["Decorate"]: (1,), OP["MemberDecorate"]: (1,), OP["TypeVoid"]: (1,),
        OP["TypeBool"]: (1,), OP["TypeInt"]: (1,), OP["TypeFloat"]: (1,), OP["TypeVector"]: (1, 2), OP["TypePointer"]: (1, 3),
        OP["Constant"]: (1, 2), OP["Variable"]: (1, 2, 4), OP["Function"]: (1, 2, 4), OP["Load"]: (1, 2, 3), OP["Store"]: (1, 2),
        OP["VectorShuffle"]: (1, 2, 3, 4), OP["CompositeExtract"]: (1, 2, 3), OP["CompositeInsert"]: (1, 2, 3, 4),
        OP["LoopMerge"]: (1, 2), OP["SelectionMerge"]: (1,)}


def ids_of(op, n):
    if op in NO_IDS:
        return ()
    if op in ONLY:
        return [j for j in ONLY[op] if j < n]
    if op == OP["ExtInst"]:
        return [j for j in range(1, n) if j != 4]
    return range(1, n)


def contents(line):
    """A table's bytes."""
    if m := re.search(r"constant \[\d+ x (?:i32|float)\] \[(.*?)\]", line):
        return b"".join(struct.pack("<I", number_of(*a_type(x))) for x in operands(m[1]))
    size = re.search(r"constant \[(\d+) x i8\] (?:zeroinitializer|c\"([^\"]*)\")", line) or refuse("a table that this cannot read", line)
    if size[2] is None:
        return bytes(int(size[1]))
    # LLVM writes a byte as two digits, and a backslash as two of them.
    data = re.sub(rb"\\(\\|[0-9A-Fa-f]{2})", lambda m: m[1] if m[1] == b"\\" else bytes([int(m[1], 16)]), size[2].encode())
    return data if len(data) == int(size[1]) else refuse("a table of another length", line)


def main():
    tool, source, target, *apart = sys.argv[1:]
    # Where a kernel has nowhere to go it stays in a loop, which is no way for a
    # shader to end.
    text = re.sub(rf"(?m)^({NAME}):(.*)\n  br label %\1$", r"\1:\2\n  ret void", open(source).read())
    done = subprocess.run([tool, "-S", f"-passes={STRUCTURE}"], input=text, capture_output=True, text=True)
    if done.returncode:
        refuse(done.stderr)
    tables, kernels, body = {}, [], None
    for line in done.stdout.split("\n"):
        if m := re.match(rf"(@{NAME}) = .*addrspace\(2\) constant ", line):
            tables[m[1]] = contents(line)
        elif line.startswith("define"):
            body = [line]
            kernels.append(body)
        elif line == "}":
            body = None
        elif body is not None:
            body.append(line)
    out = b""
    for head, *lines in kernels:
        name = re.search(rf"@({NAME})\(", head)[1]
        if "spir_kernel" not in head:
            refuse("a function that is not a kernel", head)
        used = set(re.findall(rf"@{NAME}", "\n".join(lines))) & set(tables)
        places, data = {}, b""
        for table in sorted(used):
            data += bytes(-len(data) % 16)
            places[table] = len(data)
            data += tables[table]
        data += bytes(-len(data) % 4)
        words = Module(name, places).build(head, lines, struct.unpack(f"<{len(data) // 4}I", data))
        if apart:
            open(f"{apart[0]}/{name}.spv", "wb").write(struct.pack(f"<{len(words)}I", *words))
        text = name.encode()
        out += struct.pack("<I", len(text)) + text + struct.pack(f"<{len(words) + 1}I", len(words), *words)
    open(target, "wb").write(out)
    print(f"  {len(kernels)} shaders, {len(out)} bytes")


main()

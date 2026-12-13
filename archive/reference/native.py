"""A generic native register machine for immutable RCA expressions."""

from dataclasses import dataclass
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time
import sys

import numpy as np
from numba import njit

from .representation import Expr, subterms, term


OPS = (
    "at", "rect", "constant", "threshold", "key", "pair_key", "lookup", "combine",
    "add", "sub", "mul", "abs", "absdiff", "minimum", "maximum", "floordiv",
    "lt", "equal", "not", "xor", "input", "slice", "shift", "sum", "count", "mean",
    "min", "max", "length", "sum_window", "copy", "jump_false", "jump", "known", "real", "affine",
)
OP = {name: i for i, name in enumerate(OPS)}
(AT, RECT, CONSTANT, THRESHOLD, KEY, PAIR_KEY, LOOKUP, COMBINE,
 ADD, SUB, MUL, ABS, ABSDIFF, MINIMUM, MAXIMUM, FLOORDIV,
 LT, EQUAL, NOT, XOR, INPUT, SLICE, SHIFT, SUM, COUNT, MEAN,
 MIN, MAX, LENGTH, SUM_WINDOW, COPY, JUMP_FALSE, JUMP, KNOWN, REAL, AFFINE) = range(len(OPS))
BASE_INDEX, WIDTH_INDEX, AREA_INDEX, SOFTMAX_INDEX, BINS_INDEX = range(len(OPS), len(OPS) + 5)
COST_LABELS = OPS + ("row_base", "vector_value", "rectangle_pixel", "softmax_class", "key_comparison")
DEFAULT_COSTS = np.asarray(
    [.012, .015, .012, .013, .017, .017, .025, .015,
     .014, .014, .014, .014, .014, .014, .014, .017,
     .014, .014, .013, .014, .016, .016, .016, .017, .017, .017,
     .017, .017, .013, .017, .014, .012, .011, .012, .013, .015,
     .009, .0015, .0009, .011, .001],
    dtype=np.float64,
)
_costs = DEFAULT_COSTS.copy()
_setup = None


@njit(cache=False, nogil=True)
def _execute(x, image_width, instructions, pool, widths, result, working_width, costs, profile, probabilities):
    n, inputs = x.shape
    output_width = widths[result] or inputs
    values = np.empty((n, output_width), np.float64)
    registers = np.empty((len(widths), working_width or inputs), np.float64)
    completed = np.full(len(widths), -1, np.int64)
    cost = 0.
    for row in range(n):
        if profile:
            cost += costs[BASE_INDEX]
        ip = 0
        while ip < len(instructions):
            op, dest, a, b, c, d = instructions[ip]
            if profile:
                cost += costs[op]
            if op == JUMP:
                ip = a
                continue
            if op == JUMP_FALSE:
                ip = b if registers[a, 0] == 0 else ip + 1
                continue
            if op == KNOWN:
                ip = a if completed[dest] == row else ip + 1
                continue
            width = widths[dest] or inputs
            if op == AT:
                registers[dest, 0] = np.int32(x[row, a])
            elif op == RECT:
                total = np.int64(0)
                for y in range(a, c):
                    for j in range(y * image_width + b, y * image_width + d):
                        total += np.int32(x[row, j])
                area = (c - a) * (d - b)
                registers[dest, 0] = total // area
                if profile:
                    cost += costs[AREA_INDEX] * area
            elif op == CONSTANT:
                for k in range(width):
                    registers[dest, k] = pool[a + k]
            elif op == THRESHOLD:
                registers[dest, 0] = registers[a, 0] <= pool[b]
            elif op == KEY:
                val = registers[a, 0]
                lo, hi = 0, c
                while lo < hi:
                    middle = (lo + hi) // 2
                    if val < pool[b + middle]:
                        hi = middle
                    else:
                        lo = middle + 1
                    if profile:
                        cost += costs[BINS_INDEX]
                registers[dest, 0] = lo
            elif op == PAIR_KEY:
                ka, kb = np.int64(registers[a, 0]), np.int64(registers[b, 0])
                pair = ka * c + kb
                registers[dest, 0] = pair if ka >= 0 and 0 <= kb < c and pair <= 2147483647 else -1
            elif op == LOOKUP:
                key = np.int64(registers[a, 0])
                if not 0 <= key < c:
                    key = c
                for k in range(width):
                    registers[dest, k] = pool[b + key * width + k]
            elif op == COMBINE:
                for k in range(width):
                    value = registers[a, k] + registers[b, k]
                    registers[dest, k] = np.int32(np.int64(value)) if c else value
            elif op == AFFINE:
                registers[dest, 0] = registers[a, 0] * pool[b] + pool[b + 1]
            elif op == MUL and c:
                registers[dest, 0] = registers[a, 0] * registers[b, 0]
            elif ADD <= op <= FLOORDIV:
                for k in range(width):
                    av, bv = np.int64(registers[a, k]), np.int64(registers[b, k])
                    if op == ADD:
                        value = av + bv
                    elif op == SUB:
                        value = av - bv
                    elif op == MUL:
                        value = av * bv
                    elif op == ABS:
                        value = abs(av)
                    elif op == ABSDIFF:
                        value = abs(np.int64(np.int32(av - bv)))
                    elif op == MINIMUM:
                        value = min(av, bv)
                    elif op == MAXIMUM:
                        value = max(av, bv)
                    else:
                        value = av // bv if bv else 0
                    registers[dest, k] = np.int32(value)
            elif op == LT:
                registers[dest, 0] = registers[a, 0] < registers[b, 0]
            elif op == EQUAL:
                registers[dest, 0] = registers[a, 0] == registers[b, 0]
            elif op == NOT:
                registers[dest, 0] = registers[a, 0] == 0
            elif op == XOR:
                registers[dest, 0] = (registers[a, 0] != 0) != (registers[b, 0] != 0)
            elif op == INPUT:
                for k in range(width):
                    registers[dest, k] = np.int32(x[row, k])
            elif op == SLICE:
                for k in range(width):
                    registers[dest, k] = registers[a, b + k]
            elif op == SHIFT:
                for k in range(width):
                    source = k - b
                    registers[dest, k] = registers[a, source] if 0 <= source < width else 0
            elif SUM <= op <= LENGTH:
                length = widths[a] or inputs
                if op == LENGTH:
                    registers[dest, 0] = length
                else:
                    if op == MIN or op == MAX:
                        accum = registers[a, 0]
                        for k in range(1, length):
                            av = registers[a, k]
                            accum = min(accum, av) if op == MIN else max(accum, av)
                    else:
                        accum = 0.
                        for k in range(length):
                            av = registers[a, k]
                            accum += (av != 0.) if op == COUNT else av
                    registers[dest, 0] = accum / length if op == MEAN else np.int32(np.int64(accum))
                    if profile:
                        cost += costs[WIDTH_INDEX] * length
            elif op == SUM_WINDOW:
                total = np.int64(0)
                for k in range(a, a + b):
                    total += np.int32(x[row, k])
                registers[dest, 0] = np.int32(total)
                if profile:
                    cost += costs[WIDTH_INDEX] * b
            elif op == COPY or op == REAL:
                for k in range(width):
                    registers[dest, k] = registers[a, k]
            if profile and width > 1:
                cost += costs[WIDTH_INDEX] * (width - 1)
            completed[dest] = row
            ip += 1
        if probabilities:
            maximum = registers[result, 0]
            for k in range(1, output_width):
                maximum = max(maximum, registers[result, k])
            total = 0.
            for k in range(output_width):
                val = np.exp(registers[result, k] - maximum)
                values[row, k] = val
                total += val
            for k in range(output_width):
                values[row, k] /= total
        else:
            for k in range(output_width):
                values[row, k] = registers[result, k]
    return values, cost


@dataclass(slots=True)
class NativeProgram:
    """Lowered reusable plan. Preparing one plan does not invoke JIT compilation."""

    instructions: np.ndarray
    pool: np.ndarray
    widths: np.ndarray
    result: int
    kind: str
    minimum_input_width: int
    image_bounds: tuple
    working_width: int
    dynamic_width: bool

    @property
    def size_bytes(self):
        # Bytecode, registers' widths, shared numerical storage and plan metadata.
        return self.instructions.nbytes + self.pool.nbytes + self.widths.nbytes + 16

    def _call(self, observations, profile, probabilities):
        x = np.asarray(observations)
        if x.ndim not in (2, 3) or x.dtype.kind not in "iu":
            raise ValueError("Expected a batched integer array")
        if x.ndim == 3:
            height, stride = x.shape[1:]
            x = x.reshape(len(x), height * stride)
        else:
            height, stride = 0, x.shape[1]
        if (x.shape[1] < max(1, self.minimum_input_width)
                or height < self.image_bounds[0] or stride < self.image_bounds[1]):
            raise ValueError("Program index, rectangle, or slice outside input")
        # uint8 is the fast image representation. Use int32 for other arrays
        # so changes in labels, array rank, and program types do not trigger JIT.
        dtype = np.uint8 if x.dtype == np.uint8 else np.int32
        if dtype == np.int32 and x.dtype != np.int32:
            if (x < -(2**31)).any() or (x >= 2**31).any():
                raise ValueError("Integer observations must fit signed int32")
        x = np.ascontiguousarray(x, dtype=dtype)
        if not x.flags.writeable:
            # The kernel never modifies inputs. A read-only NumPy view would
            # nonetheless add a Numba signature and compile it while timing.
            x = x.copy()
        working_width = max(self.working_width, x.shape[1]) if self.dynamic_width else self.working_width
        output, cost = _execute(x, stride, self.instructions, self.pool, self.widths,
                                self.result, working_width, _costs, profile, probabilities)
        if profile and self.kind == "scores":
            cost += _costs[SOFTMAX_INDEX] * output.shape[1] * len(output)
        if self.kind in ("int", "key", "bool", "real"):
            output = output[:, 0]
        if self.kind in ("int", "key", "seq"):
            output = output.astype(np.int32)
        elif self.kind == "bool":
            output = output.astype(bool)
        return (output, float(cost / len(output)) if len(output) else 0.) if profile else output

    def run(self, x, profile=False):
        """Compute scores or typed values and optionally estimate mean inference µs."""
        return self._call(x, profile, False)

    def predict(self, x):
        """Predict probabilities for a score program, using a fused native softmax."""
        if self.kind != "scores":
            raise ValueError("Probability prediction requires a score-vector program")
        return self._call(x, False, True)

    __call__ = run


class Lower:
    def __init__(self):
        self.instructions = []
        self.registers = {}
        self.pool = []
        self.storage = {}
        self.emitted = set()

    def data(self, *values):
        if values not in self.storage:
            self.storage[values] = len(self.pool)
            self.pool.extend(values)
        return self.storage[values]

    def emit(self, op, target=0, a=0, b=0, c=0, d=0):
        self.instructions.append([OP[op], target, a, b, c, d])
        return len(self.instructions) - 1

    def conditional(self, node, available, target):
        guard, *branches = node.args
        mask = self.lower(guard, available)
        if node.op == "both":
            branches.append(term("flag", 0))
        elif node.op == "either":
            branches.insert(0, term("flag", 1))
        yes, no = branches
        branch = self.emit("jump_false", a=mask)
        left = available.copy()
        self.emit("copy", target, self.lower(yes, left))
        join = self.emit("jump")
        self.instructions[branch][3] = len(self.instructions)
        right = available.copy()
        self.emit("copy", target, self.lower(no, right))
        self.instructions[join][2] = len(self.instructions)
        available.update(left & right)

    def lower(self, node, available):
        target = self.registers.setdefault(node, len(self.registers))
        if node in available:
            return target
        skipped = self.emit("known", target) if node in self.emitted else None
        before = available.copy() if skipped is not None else None
        op, args = node.op, node.args
        if op in ("choose", "select", "both", "either"):
            self.conditional(node, available, target)
        elif op in ("at", "read"):
            self.emit("at", target, *args)
        elif op in ("rect", "sum_window"):
            self.emit(op, target, *args)
        elif op in ("scalar", "flag", "const", "scores"):
            values = args[0] if op == "scores" else args
            self.emit("constant", target, self.data(*values))
        elif op == "lookup":
            key, rows, default = args
            flattened = (*rows, default) if node.kind == "real" else tuple(v for row in (*rows, default) for v in row)
            self.emit(op, target, self.lower(key, available), self.data(*flattened), len(rows))
        elif op == "key":
            val, edges = args
            self.emit(op, target, self.lower(val, available), self.data(*edges), len(edges))
        elif op == "affine":
            val, slope, intercept = args
            self.emit(op, target, self.lower(val, available), self.data(slope, intercept))
        elif op == "threshold":
            val, threshold = args
            self.emit(op, target, self.lower(val, available), self.data(threshold))
        else:
            operands = [self.lower(x, available) if isinstance(x, Expr) else x for x in args]
            if op == "combine":
                operands.append(node.kind == "int")
            elif op == "mul":
                operands.append(node.kind == "real")
            # A unary integer absolute uses the same operand for both register arguments.
            if op == "abs":
                operands.append(operands[0])
            canonical = {"add_seq": "add", "sub_seq": "sub", "absdiff_seq": "absdiff"}.get(op, op)
            self.emit(canonical, target, *operands)
        if skipped is not None:
            self.instructions[skipped][2] = len(self.instructions)
            available.intersection_update(before)
        available.add(node)
        self.emitted.add(node)
        return target


def compile_native(node):
    """Lower an immutable expression to compact instructions in topological order."""
    compiler = Lower()
    result = compiler.lower(node, set())
    widths = np.asarray([term.width for term in compiler.registers], dtype=np.int32)
    nodes = subterms(node)
    bound = max(
        (expr.args[0] + 1 if expr.op in ("at", "read")
         else sum(expr.args) if expr.op == "sum_window"
         else expr.args[2] if expr.op == "slice" and not expr.args[0].width else 0)
        for expr in nodes
    )
    bounds = tuple(max((expr.args[d] for expr in nodes if expr.op == "rect"), default=0)
                   for d in (2, 3))
    return NativeProgram(np.asarray(compiler.instructions, dtype=np.int32),
                         np.asarray(compiler.pool, dtype=np.float64), widths, result, node.kind, bound, bounds,
                         int(widths.max()), not widths.min())


def _rss():
    return getrusage(RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def _microseconds(expression, x, *, probabilities=False, repeats=7):
    program = compile_native(expression)
    run = program.predict if probabilities else program.run
    run(x)
    values = []
    for _ in range(repeats):
        # CPU time suppresses scheduler pauses while calibrating small kernels.
        start = process_time()
        run(x)
        values.append((process_time() - start) * 1e6 / len(x))
    return float(np.median(values))


def set_operation_costs(mapping):
    """Use a recorded calibration to match objective costs across processes."""
    names = set(COST_LABELS)
    if set(mapping) not in (names, names - {"affine"}):
        raise ValueError("A cost calibration must specify every existing operation")
    # Older frozen runs contain no affine operation. Preserve their charges
    # and use the provisional affine cost when replaying their calibration.
    costs = np.asarray([mapping.get(name, default) for name, default in
                        zip(COST_LABELS, DEFAULT_COSTS, strict=True)], dtype=np.float64)
    if not np.isfinite(costs).all() or (costs <= 0).any():
        raise ValueError("Calibration costs must be finite positive numbers")
    _costs[:] = costs


def warmup():
    """Compile the generic executor and measure small data-independent operation costs."""
    global _setup
    if _setup is not None:
        return _setup.copy()
    wall, cpu = perf_counter(), process_time()
    rss_start = _rss()
    sample = np.random.default_rng(1).integers(0, 256, size=(12288, 16, 16), dtype=np.uint8)
    template = compile_native(term("scalar", 0.))
    for dtype in (np.uint8, np.int32):
        template.run(sample[:1].astype(dtype))
    compilation = {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu}
    a, b = term("at", 0), term("at", 1)
    k = term("key", a, (32., 128., 224.))
    scores = term("scores", tuple(float(i) for i in range(10)))
    constant = _microseconds(term("scalar", 0.), sample)
    at = _microseconds(a, sample)
    threshold = _microseconds(term("threshold", a, 128), sample)
    key = _microseconds(k, sample)
    rect1 = _microseconds(term("rect", 0, 0, 1, 1), sample)
    rect64 = _microseconds(term("rect", 0, 0, 8, 8), sample)
    correction = _microseconds(term("combine", scores, scores), sample)
    score_cost = _microseconds(scores, sample)
    class_lookup = _microseconds(term("lookup", k, ((1.,) * 10,) * 4, (0.,) * 10), sample)
    probabilities = _microseconds(scores, sample, probabilities=True)

    # Values smaller than the timing resolution retain a small nonzero
    # instruction cost. The ordinary Python inference wrapper is measured
    # separately because its fixed overhead depends strongly on batch size.
    def measured(delta, minimum=.002):
        return max(minimum, delta)

    area_cost = measured((rect64 - rect1) / 63, .0002)
    vector_cost = measured((score_cost - constant) / 18, .0005)
    _costs[BASE_INDEX] = measured(constant * .55)
    _costs[CONSTANT] = measured(constant - _costs[BASE_INDEX])
    _costs[AT] = measured(at - _costs[BASE_INDEX])
    _costs[THRESHOLD] = measured(threshold - at)
    _costs[AFFINE] = measured(_microseconds(term("affine", a, .5, 1.25), sample) - at)
    _costs[BINS_INDEX] = measured((key - at) / 9, .0005)
    _costs[KEY] = measured(key - at - 2.3 * _costs[BINS_INDEX])
    _costs[RECT] = measured(rect1 - _costs[BASE_INDEX] - area_cost)
    _costs[AREA_INDEX] = area_cost
    _costs[COMBINE] = measured(correction - score_cost - 9 * vector_cost)
    _costs[LOOKUP] = measured(class_lookup - key - 9 * vector_cost)
    _costs[WIDTH_INDEX] = vector_cost
    _costs[SOFTMAX_INDEX] = measured((probabilities - score_cost) / 10, .003)
    for name in ("add", "sub", "mul", "absdiff", "minimum", "maximum", "floordiv"):
        arithmetic = _microseconds(term(name, a, b), sample)
        _costs[OP[name]] = measured(arithmetic - at - _costs[AT])
    _setup = {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
              "starting_peak_rss_mib": rss_start, "peak_rss_mib": _rss(),
              "generic_compilation": compilation,
               "operation_cost_us": dict(zip(COST_LABELS, map(float, _costs), strict=True))}
    return _setup.copy()

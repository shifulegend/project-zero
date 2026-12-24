/*
 * src/tokenizer/chat_template_eval.cpp
 *
 * Runtime: evaluates and renders the AST. Split out of chat_template.cpp; the code is unchanged.
 * One function per node type; the filters, string methods and builtin functions live in
 * chat_template_builtins.cpp.
 */

#include <climits>
#include <cstring>

#include "chat_template_internal.hpp"

static Value eval(const Node *n, Scope &sc);

static Value eval_getitem(const Node *n, Scope &sc) {
    Value obj = eval(n->ch[0].get(), sc);
    Value key = eval(n->ch[1].get(), sc);
    if (obj.type == VType::Object) {
        auto it = obj.obj.find(key.to_str());
        return (it != obj.obj.end()) ? it->second : Value();
    }
    if (obj.type == VType::Array && key.type == VType::Int) {
        long long idx = key.i;
        if (idx < 0) idx += (long long)obj.arr.size();
        if (idx >= 0 && (size_t)idx < obj.arr.size()) return obj.arr[(size_t)idx];
    }
    return Value();
}

/* Slice bound, CPython style: a negative index counts from the end, then clamp into [lo, hi]. */
static long long clamp_index(long long v, long long len, long long lo, long long hi) {
    return v < 0 ? std::max<long long>(lo, v + len) : std::min(v, hi);
}

/* Integer value of slice part `idx` of n (start, stop or step), `dflt` when it is omitted. */
static long long slice_part(const Node *n, Scope &sc, int idx, long long dflt) {
    return n->ch[idx] ? eval(n->ch[idx].get(), sc).to_int() : dflt;
}

/* Python slice `obj[start:stop:step]`, any part optional.
 * Arrays only (the one real-world use seen, Qwen 3.6's `messages[::-1]`, is array reversal) --
 * mirrors CPython's clamping/negative-index rules (PySlice_GetIndicesEx). */
static Value eval_getslice(const Node *n, Scope &sc) {
    Value obj = eval(n->ch[0].get(), sc);
    if (obj.type != VType::Array) return Value();
    long long len  = (long long)obj.arr.size();
    long long step = slice_part(n, sc, 3, 1);
    if (step == 0) step = 1;
    long long start, stop;
    if (step > 0) {
        start = clamp_index(slice_part(n, sc, 1, 0), len, 0, len);
        stop  = clamp_index(slice_part(n, sc, 2, len), len, 0, len);
    } else {
        start = clamp_index(slice_part(n, sc, 1, len - 1), len, -1, len - 1);
        /* an omitted stop is -1 = "before index 0", not "the last element" */
        stop = n->ch[2] ? clamp_index(slice_part(n, sc, 2, -1), len, -1, len - 1) : -1;
    }
    Value out;
    out.type = VType::Array;
    for (long long i = start; step > 0 ? (i < stop) : (i > stop); i += step)
        out.arr.push_back(obj.arr[(size_t)i]);
    return out;
}

static Value eval_getattr(const Node *n, Scope &sc) {
    Value obj = eval(n->ch[0].get(), sc);
    if (obj.type == VType::Object) {
        auto it = obj.obj.find(n->sval);
        if (it != obj.obj.end()) return it->second;
    }
    if (obj.type == VType::Array) {
        if (n->sval == "length" || n->sval == "size") return Value((long long)obj.arr.size());
    }
    return Value();
}

static bool both_int(const Value &l, const Value &r) {
    return l.type == VType::Int && r.type == VType::Int;
}

/* `a op b` on integers; a zero divisor (or LLONG_MIN / -1) is undefined. + - * wrap around
 * (2026-12-10: computed unsigned, signed overflow on template literals was undefined behaviour). */
static Value int_arith(char op, long long a, long long b) {
    const unsigned long long ua = (unsigned long long)a, ub = (unsigned long long)b;
    switch (op) {
        case '+':
            return Value((long long)(ua + ub));
        case '-':
            return Value((long long)(ua - ub));
        case '*':
            return Value((long long)(ua * ub));
        default:
            break;
    }
    if (b == 0 || (b == -1 && a == LLONG_MIN)) return Value();
    return Value(op == '/' ? a / b : a % b);
}

/* Arithmetic; anything non-integer is undefined, except `+` / `~` which join text (`+` adds
 * two integers, as in Jinja). Returns false if `op` is not an arithmetic operator. */
static bool arith_apply(const std::string &op, const Value &l, const Value &r, Value &out) {
    if (op == "+" && both_int(l, r)) {
        out = int_arith('+', l.i, r.i);
        return true;
    }
    if (op == "+" || op == "~") {
        out = Value(l.to_str() + r.to_str());
        return true;
    }
    if (op.size() != 1 || !strchr("-*/%", op[0])) return false;
    out = both_int(l, r) ? int_arith(op[0], l.i, r.i) : Value();
    return true;
}

/* `<`, `<=`, `>`, `>=` as the sign test on a three-way comparison result. */
static bool order_apply(const std::string &op, int c, bool &result) {
    static const char *const ORDER_OPS[4] = {"<", "<=", ">", ">="};
    for (int i = 0; i < 4; i++) {
        if (op != ORDER_OPS[i]) continue;
        const bool tests[4] = {c < 0, c <= 0, c > 0, c >= 0};
        result              = tests[i];
        return true;
    }
    return false;
}

/* Equality and ordering. Returns false if `op` is not a comparison operator. */
static bool compare_apply(const std::string &op, const Value &l, const Value &r, Value &out) {
    if (op == "==" || op == "!=") {
        out = Value(l.equals(r) == (op == "=="));
        return true;
    }
    bool result = false;
    if (!order_apply(op, l.cmp(r), result)) return false;
    out = Value(result);
    return true;
}

/* `l in r` for strings (substring), arrays (element) and objects (key). */
static bool contains(const Value &l, const Value &r) {
    std::string ls = l.to_str();
    if (r.type == VType::Str) return r.s.find(ls) != std::string::npos;
    if (r.type == VType::Array) {
        for (const auto &x : r.arr)
            if (x.equals(l)) return true;
        return false;
    }
    if (r.type == VType::Object) return r.obj.count(ls) > 0;
    return false;
}

/* `l not in r`: like `in`, except that an object is never searched (it always yields true). */
static bool not_contained(const Value &l, const Value &r) {
    if (r.type == VType::Object) return true;
    return !contains(l, r);
}

/* Arithmetic, comparison and membership on two evaluated operands. */
static Value binop_apply(const std::string &op, Value &l, Value &r) {
    Value out;
    if (arith_apply(op, l, r, out) || compare_apply(op, l, r, out)) return out;
    if (op == "in") return Value(contains(l, r));
    if (op == "not_in") return Value(not_contained(l, r));
    return Value();
}

static Value eval_binop(const Node *n, Scope &sc) {
    const std::string &op = n->sval;
    /* Short-circuit boolean ops */
    if (op == "and") {
        Value l = eval(n->ch[0].get(), sc);
        return l.truthy() ? eval(n->ch[1].get(), sc) : l;
    }
    if (op == "or") {
        Value l = eval(n->ch[0].get(), sc);
        return l.truthy() ? l : eval(n->ch[1].get(), sc);
    }

    Value l = eval(n->ch[0].get(), sc);
    Value r = eval(n->ch[1].get(), sc);
    return binop_apply(op, l, r);
}

static Value eval_unop(const Node *n, Scope &sc) {
    Value v = eval(n->ch[0].get(), sc);
    if (n->sval == "not") return Value(!v.truthy());
    if (n->sval == "-" && v.type == VType::Int) return Value(-v.i);
    return Value();
}

/* `x is defined`: a plain name asks the scope, anything else is defined unless it evaluates to
 * undefined. */
static bool test_defined(const Node *n, Scope &sc) {
    if (n->ch.empty()) return false;
    if (n->ch[0]->type == NT::Ident) return sc.has(n->ch[0]->sval);
    return eval(n->ch[0].get(), sc).type != VType::Undef;
}

static bool vt_none(const Value &v) {
    return v.type == VType::None;
}
static bool vt_string(const Value &v) {
    return v.type == VType::Str;
}
static bool vt_number(const Value &v) {
    return v.type == VType::Int || v.type == VType::Float;
}
static bool vt_iterable(const Value &v) {
    return v.type == VType::Array || v.type == VType::Str;
}
static bool vt_mapping(const Value &v) {
    return v.type == VType::Object;
}
static bool vt_odd(const Value &v) {
    return v.to_int() % 2 != 0;
}
static bool vt_even(const Value &v) {
    return v.to_int() % 2 == 0;
}

typedef struct {
    const char *name;
    bool (*fn)(const Value &);
} ValueTest;

/* The tests that look at the evaluated operand (`defined` is separate: it must not evaluate a
 * plain name). */
static const ValueTest VALUE_TESTS[] = {
    {"none", vt_none},       {"None", vt_none},     {"string", vt_string},
    {"integer", vt_number},  {"number", vt_number}, {"iterable", vt_iterable},
    {"mapping", vt_mapping}, {"odd", vt_odd},       {"even", vt_even},
};

static bool is_test_result(const Node *n, Scope &sc) {
    const std::string &test = n->sval;
    if (test == "defined") return test_defined(n, sc);
    if (n->ch.empty()) return false;
    /* The operand is evaluated only for a test that uses it. */
    for (const ValueTest &t : VALUE_TESTS)
        if (test == t.name) return t.fn(eval(n->ch[0].get(), sc));
    return false;
}

/* `x is defined / none / string / ...`, optionally negated (`is not`). */
static Value eval_isdef(const Node *n, Scope &sc) {
    bool result = is_test_result(n, sc);
    return Value(n->bval ? !result : result);
}

/* Macros execute in their *definition* scope (root), not the call site's — matches real Jinja and
 * keeps this simple (no closures to capture). ch[0]=body, ch[1..]=Param descriptors. Bind Kwarg
 * call args to their named param first, then fill remaining params positionally in declaration
 * order from the leftover (non-Kwarg) call args, then defaults for anything still unbound. */
static Value eval_macro_call(const Node *n, Scope &sc, const Node *def) {
    /* Macros execute in their *definition* scope (root), not
     * the call site's — matches real Jinja and keeps this
     * simple (no closures to capture). ch[0]=body,
     * ch[1..]=Param descriptors. Bind Kwarg call args to their
     * named param first, then fill remaining params
     * positionally in declaration order from the leftover
     * (non-Kwarg) call args, then defaults for anything still
     * unbound. */
    Scope msc(&sc.root());
    std::vector<std::string> bound_names;
    std::vector<size_t> positional_arg_idx;
    for (size_t i = 1; i < n->ch.size(); i++) {
        if (n->ch[i]->type == NT::Kwarg) {
            msc.set(n->ch[i]->sval, eval(n->ch[i]->ch[0].get(), sc));
            bound_names.push_back(n->ch[i]->sval);
        } else {
            positional_arg_idx.push_back(i);
        }
    }
    size_t pos_i = 0;
    for (size_t i = 1; i < def->ch.size(); i++) {
        const Node *param = def->ch[i].get();
        if (std::find(bound_names.begin(), bound_names.end(), param->sval) != bound_names.end())
            continue;
        Value pv = (pos_i < positional_arg_idx.size())
                       ? eval(n->ch[positional_arg_idx[pos_i++]].get(), sc)
                       : (!param->ch.empty() ? eval(param->ch[0].get(), msc) : Value());
        msc.set(param->sval, std::move(pv));
    }
    std::string macro_out;
    jinja_exec(def->ch[0].get(), msc, macro_out);
    return Value(std::move(macro_out));
}

/* An empty `dict()` / `list()`: the only construction these builtins do. */
static Value empty_container(VType type) {
    Value v;
    v.type = type;
    return v;
}

/* A call by name: a builtin, or a macro defined in the template; none value for an unknown name. */
static Value eval_named_call(const std::string &fname, const Node *n, Scope &sc) {
    if (fname == "raise_exception") return Value(); /* no-op */
    if (fname == "namespace") return jinja_call_namespace(n, sc);
    if (fname == "range") return jinja_call_range(n, sc);
    if (fname == "dict") return empty_container(VType::Object);
    if (fname == "list") return empty_container(VType::Array);
    if (const Node *def = sc.find_macro(fname)) return eval_macro_call(n, sc, def);
    return Value();
}

static Value eval_call(const Node *n, Scope &sc) {
    /* ch[0] = function expr, ch[1..] = args */
    if (!n->ch.empty() && n->ch[0]->type == NT::Getattr) return jinja_string_method(n, sc);

    std::string fname;
    if (!n->ch.empty() && n->ch[0]->type == NT::Ident) fname = n->ch[0]->sval;
    return eval_named_call(fname, n, sc);
}

/* Literal nodes (and anything unknown) -- the dispatch tail. */
static Value eval_literal(const Node *n) {
    switch (n->type) {
        case NT::LitStr:
            return Value(n->sval);
        case NT::LitInt:
            return Value(n->ival);
        case NT::LitBool:
            return Value(n->bval);
        case NT::LitNone:
            return Value(VType::None);
        default:
            return Value();
    }
}

/* Subscripts, attributes, filters and calls. */
static Value eval_access(const Node *n, Scope &sc) {
    switch (n->type) {
        case NT::Getitem:
            return eval_getitem(n, sc);
        case NT::Getslice:
            return eval_getslice(n, sc);
        case NT::Getattr:
            return eval_getattr(n, sc);
        case NT::Filter:
            return jinja_filter(n, sc);
        case NT::Call:
            return eval_call(n, sc);
        default:
            return eval_literal(n);
    }
}

static Value eval_ternary(const Node *n, Scope &sc) {
    Value cond = eval(n->ch[1].get(), sc);
    return cond.truthy() ? eval(n->ch[0].get(), sc) : eval(n->ch[2].get(), sc);
}

static Value eval(const Node *n, Scope &sc) {
    if (!n) return Value();
    switch (n->type) {
        case NT::Ident:
            return sc.get(n->sval);
        case NT::Binop:
            return eval_binop(n, sc);
        case NT::Unop:
            return eval_unop(n, sc);
        case NT::IsDef:
            return eval_isdef(n, sc);
        case NT::Ternary:
            return eval_ternary(n, sc);
        /* Transparent pass-through: only namespace() and macro-call argument binding (see
         * eval_call) actually inspect a Kwarg's name; every other positional consumer
         * (range()/dict()/list(), builtin filters' arg(i)) just wants the value. */
        case NT::Kwarg:
            return eval(n->ch[0].get(), sc);
        default:
            return eval_access(n, sc);
    }
}

Value jinja_eval(const Node *n, Scope &sc) {
    return eval(n, sc);
}

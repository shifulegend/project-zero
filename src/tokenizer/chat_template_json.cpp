/*
 * chat_template_json.cpp — JSON for the chat-template engine: the `tojson` filter (a value as JSON
 * text, Python's json.dumps separators) and the parser that turns the messages / tools JSON an API
 * request carries into template values (chat_template_apply_ex).
 */

#include <cmath>
#include <cstring>

#include "chat_template_internal.hpp"

/* ── Value -> JSON text ───────────────────────────────────────────────────────────────── */

static void json_string(const std::string &s, std::string &out) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
        }
    }
    out += '"';
}

static void json_float(double f, std::string &out) {
    if (!std::isfinite(f)) {
        out += "null";
        return;
    }
    char buf[40];
    snprintf(buf, sizeof(buf), "%.15g", f);
    if (strtod(buf, nullptr) != f) snprintf(buf, sizeof(buf), "%.17g", f);
    out += buf;
    if (!strpbrk(buf, ".eE")) out += ".0"; /* a float stays a float, as in Python */
}

namespace {

void write_array(const Value &v, std::string &out) {
    out += '[';
    for (size_t i = 0; i < v.arr.size(); i++) {
        if (i) out += ", ";
        jinja_value_to_json(v.arr[i], out);
    }
    out += ']';
}

void write_object(const Value &v, std::string &out) {
    out += '{';
    bool first = true;
    for (const auto &kv : v.obj) {
        if (!first) out += ", ";
        first = false;
        json_string(kv.first, out);
        out += ": ";
        jinja_value_to_json(kv.second, out);
    }
    out += '}';
}

} // namespace

void jinja_value_to_json(const Value &v, std::string &out) {
    switch (v.type) {
        case VType::Undef:
        case VType::None:
            out += "null";
            break;
        case VType::Bool:
            out += v.b ? "true" : "false";
            break;
        case VType::Int:
            out += std::to_string(v.i);
            break;
        case VType::Float:
            json_float(v.f, out);
            break;
        case VType::Str:
            json_string(v.s, out);
            break;
        case VType::Array:
            write_array(v, out);
            break;
        case VType::Object:
            write_object(v, out);
            break;
    }
}

/* ── JSON text -> Value ───────────────────────────────────────────────────────────────── */

namespace {

constexpr int kMaxDepth = 48;

struct JsonReader {
    const char *p;
    int depth = 0;

    void ws() {
        while (*p && strchr(" \t\n\r", *p)) p++;
    }
};

bool read_value(JsonReader &r, Value &out);

void append_utf8(std::string &s, unsigned cp) {
    if (cp < 0x80) {
        s += (char)cp;
    } else if (cp < 0x800) {
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += (char)(0xE0 | (cp >> 12));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    } else {
        s += (char)(0xF0 | (cp >> 18));
        s += (char)(0x80 | ((cp >> 12) & 0x3F));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    }
}

bool read_hex4(const char *p, unsigned &cp) {
    cp = 0;
    for (int i = 0; i < 4; i++) {
        if (!isxdigit((unsigned char)p[i])) return false;
        cp = cp * 16 +
             (unsigned)(isdigit((unsigned char)p[i]) ? p[i] - '0' : (tolower(p[i]) - 'a' + 10));
    }
    return true;
}

/* \uXXXX (with a surrogate pair) at *p, after the backslash and the 'u'. */
bool read_unicode(JsonReader &r, std::string &s) {
    unsigned cp;
    if (!read_hex4(r.p, cp)) return false;
    r.p += 4;
    bool high = cp >= 0xD800 && cp < 0xDC00;
    if (high && r.p[0] == '\\' && r.p[1] == 'u') {
        unsigned lo;
        if (read_hex4(r.p + 2, lo) && lo >= 0xDC00 && lo < 0xE000) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            r.p += 6;
        }
    }
    append_utf8(s, cp);
    return true;
}

bool read_escape(JsonReader &r, std::string &s) {
    char e = *r.p++;
    switch (e) {
        case 'n':
            s += '\n';
            return true;
        case 't':
            s += '\t';
            return true;
        case 'r':
            s += '\r';
            return true;
        case 'b':
            s += '\b';
            return true;
        case 'f':
            s += '\f';
            return true;
        case '"':
        case '\\':
        case '/':
            s += e;
            return true;
        case 'u':
            return read_unicode(r, s);
        default:
            return false;
    }
}

bool read_string(JsonReader &r, std::string &s) {
    if (*r.p != '"') return false;
    r.p++;
    while (*r.p && *r.p != '"') {
        if (*r.p == '\\') {
            r.p++;
            if (!read_escape(r, s)) return false;
        } else {
            s += *r.p++;
        }
    }
    if (*r.p != '"') return false;
    r.p++;
    return true;
}

bool read_number(JsonReader &r, Value &out) {
    const char *start = r.p;
    char *end         = nullptr;
    double f          = strtod(start, &end);
    if (end == start) return false;
    std::string lit(start, (size_t)(end - start));
    r.p = end;
    if (lit.find_first_of(".eE") == std::string::npos) {
        out = Value((long long)strtoll(lit.c_str(), nullptr, 10));
        if (std::to_string(out.i) == lit || lit == "-0") return true;
    }
    out = Value(f);
    return true;
}

bool read_word(JsonReader &r, Value &out) {
    static const struct {
        const char *word;
        int kind;
    } words[] = {{"true", 1}, {"false", 2}, {"null", 3}};
    for (const auto &w : words) {
        size_t n = strlen(w.word);
        if (strncmp(r.p, w.word, n) != 0) continue;
        r.p += n;
        out = w.kind == 3 ? Value(VType::None) : Value(w.kind == 1);
        return true;
    }
    return false;
}

bool read_array(JsonReader &r, Value &out) {
    out = Value(VType::Array);
    r.p++;
    r.ws();
    if (*r.p == ']') return r.p++, true;
    for (;;) {
        Value item;
        if (!read_value(r, item)) return false;
        out.arr.push_back(std::move(item));
        r.ws();
        if (*r.p == ',') {
            r.p++;
            continue;
        }
        if (*r.p != ']') return false;
        r.p++;
        return true;
    }
}

bool read_object(JsonReader &r, Value &out) {
    out = Value(VType::Object);
    r.p++;
    r.ws();
    if (*r.p == '}') return r.p++, true;
    for (;;) {
        r.ws();
        std::string key;
        if (!read_string(r, key)) return false;
        r.ws();
        if (*r.p++ != ':') return false;
        Value item;
        if (!read_value(r, item)) return false;
        out.obj[key] = std::move(item);
        r.ws();
        if (*r.p == ',') {
            r.p++;
            continue;
        }
        if (*r.p != '}') return false;
        r.p++;
        return true;
    }
}

/* A string, number or word: the scalar JSON values. */
bool read_scalar(JsonReader &r, Value &out) {
    if (*r.p == '"') {
        std::string s;
        bool ok = read_string(r, s);
        out     = Value(std::move(s));
        return ok;
    }
    if (*r.p == '-' || isdigit((unsigned char)*r.p)) return read_number(r, out);
    return read_word(r, out);
}

bool read_value(JsonReader &r, Value &out) {
    if (++r.depth > kMaxDepth) return false;
    r.ws();
    bool ok;
    if (*r.p == '{')
        ok = read_object(r, out);
    else if (*r.p == '[')
        ok = read_array(r, out);
    else
        ok = read_scalar(r, out);
    r.depth--;
    return ok;
}

} /* namespace */

bool jinja_json_to_value(const char *text, Value &out) {
    if (!text) return false;
    JsonReader r{text};
    if (!read_value(r, out)) return false;
    r.ws();
    return *r.p == '\0';
}

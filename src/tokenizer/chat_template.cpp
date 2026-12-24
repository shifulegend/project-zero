/*
 * chat_template.cpp — C++17 Jinja2 engine for LLM chat templates.
 *
 * Architecture mirrors llama.cpp's common/jinja: lexer → parser (AST) → runtime.
 * Exposed as a plain C function via extern "C" so the C99 engine calls it
 * without any ABI friction.
 *
 * Jinja2 subset supported (covers every real-world LLM chat template):
 *   DeepSeek-V2, ChatML (Qwen/SmolLM2), Llama-3, Mistral, Phi-3, Gemma-2
 *
 * Design principles:
 *   - No external dependencies: pure C++17 + STL
 *   - CPU-first: template rendering is a one-time pre-inference cost
 *   - Dynamic: all behaviour driven by the template string from the GGUF
 */

#include "tokenizer/chat_template.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "chat_template_internal.hpp"

/* ======================================================================== *
 *  SECTION 6 — PUBLIC C API
 * ======================================================================== */

/* Parses and runs `tmpl` over the given messages (and tools, when `tools` is an array): the
 * rendered text on the heap, or nullptr on error. */
static char *render(const char *tmpl_cstr, Value msgs, const Value *tools,
                    const char *bos_token_str, const char *eos_token_str,
                    int add_generation_prompt) {
    try {
        auto toks = jinja_lex(std::string(tmpl_cstr));
        Parser p{toks, 0};
        auto ast = jinja_parse_block(p);

        Scope sc;
        sc.set("bos_token", Value(bos_token_str ? bos_token_str : ""));
        sc.set("eos_token", Value(eos_token_str ? eos_token_str : ""));
        sc.set("add_generation_prompt", Value(add_generation_prompt != 0));
        sc.set("messages", std::move(msgs));
        if (tools) sc.set("tools", *tools);

        std::string out;
        jinja_exec(ast.get(), sc, out);

        char *result = (char *)malloc(out.size() + 1);
        if (result) memcpy(result, out.c_str(), out.size() + 1);
        return result;

    } catch (...) {
        return nullptr;
    }
}

extern "C" {

char *chat_template_apply(const char *tmpl_cstr, const char *const *roles,
                          const char *const *contents, int n_messages, const char *bos_token_str,
                          const char *eos_token_str, int add_generation_prompt) {
    if (!tmpl_cstr) return nullptr;
    Value msgs;
    msgs.type = VType::Array;
    for (int i = 0; i < n_messages; i++) {
        Value msg;
        msg.type           = VType::Object;
        msg.obj["role"]    = Value(roles && roles[i] ? roles[i] : "");
        msg.obj["content"] = Value(contents && contents[i] ? contents[i] : "");
        msgs.arr.push_back(std::move(msg));
    }
    return render(tmpl_cstr, std::move(msgs), nullptr, bos_token_str, eos_token_str,
                  add_generation_prompt);
}

/* A message without text reads as "" (an assistant turn that only calls tools has null content). */
static void fill_message_content(Value &msgs) {
    for (Value &m : msgs.arr) {
        if (m.type != VType::Object) continue;
        Value &c = m.obj["content"];
        if (c.type == VType::Undef || c.type == VType::None) c = Value("");
        if (m.obj["role"].type != VType::Str) m.obj["role"] = Value("");
    }
}

char *chat_template_apply_ex(const char *tmpl_cstr, const char *messages_json,
                             const char *tools_json, const char *bos_token_str,
                             const char *eos_token_str, int add_generation_prompt) {
    if (!tmpl_cstr) return nullptr;
    Value msgs, tools;
    if (!jinja_json_to_value(messages_json, msgs) || msgs.type != VType::Array) return nullptr;
    fill_message_content(msgs);
    bool has_tools = tools_json && tools_json[0];
    if (has_tools && (!jinja_json_to_value(tools_json, tools) || tools.type != VType::Array))
        return nullptr;
    return render(tmpl_cstr, std::move(msgs), has_tools ? &tools : nullptr, bos_token_str,
                  eos_token_str, add_generation_prompt);
}

uint64_t chat_template_lex_digest(const char *tmpl) {
    uint64_t h = 1469598103934665603ull;
    auto mix   = [&h](const void *p, size_t n) {
        const unsigned char *b = (const unsigned char *)p;
        for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    };
    for (const Token &k : jinja_lex(std::string(tmpl ? tmpl : ""))) {
        int type = (int)k.type;
        mix(&type, sizeof type);
        mix(k.sval.data(), k.sval.size());
        char sep = 0;
        mix(&sep, 1);
        mix(&k.ival, sizeof k.ival);
    }
    return h;
}

} /* extern "C" */

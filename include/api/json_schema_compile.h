#ifndef TN_API_JSON_SCHEMA_COMPILE_H
#define TN_API_JSON_SCHEMA_COMPILE_H

/*
 * json_schema_compile.h — a JSON Schema document into the JsonSchema that sampling/schema_grammar.h
 * constrains generation with.
 *
 * The subset: "type" (a name or a list of names: string, number, integer, boolean, null, object,
 * array), "properties", "required", "enum" and "const" (strings, numbers, booleans, null),
 * "items" (one schema), "additionalProperties" (true or false) and, nested to any depth up to
 * SCHEMA_MAX_DEPTH, any of these inside "properties" and "items". The annotations "description",
 * "title", "$schema", "$id", "$comment", "default" and "examples" are accepted and ignored. Any
 * other keyword is refused by name. Limits: SCHEMA_MAX_NODES sub-schemas, SCHEMA_MAX_PROPS
 * properties and SCHEMA_MAX_ENUM enum values per schema.
 */

#include <stddef.h>

#include "sampling/schema_grammar.h"

/* Compiles `text` (a JSON Schema as JSON text). Returns 1 and a schema for json_schema_free() in
 * *out, or 0 with a one-line reason in `err` ("unsupported JSON Schema keyword \"pattern\""). */
int json_schema_compile(const char *text, JsonSchema **out, char *err, size_t errcap);

/* One function a call may name: its name and the text of the schema of its arguments. */
typedef struct {
    const char *name;
    const char *arguments;
} ToolCallSpec;

/* Compiles the grammar of ONE call to ONE of `n` functions: {"name": <one of the names>,
 * "arguments": <that function's schema>}, the schema picked by the name written. The arguments
 * schemas follow the subset above; on failure `err` names the function whose schema was refused. */
int json_schema_compile_calls(const ToolCallSpec *specs, int n, JsonSchema **out, char *err,
                              size_t errcap);

#endif /* TN_API_JSON_SCHEMA_COMPILE_H */

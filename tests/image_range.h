/* image_range.h -- is an address inside the running program's image (its string literals and
 * static data)? GNU ld exposes the bounds as symbols; Mach-O does not, so macOS asks the loader. */
#ifndef TESTS_IMAGE_RANGE_H
#define TESTS_IMAGE_RANGE_H

#include <stdint.h>

#ifdef __APPLE__
#include <dlfcn.h>
static int image_contains(uintptr_t v) {
    Dl_info info; /* a literal lies inside a loaded image; heap and stack do not */
    return dladdr((const void *)v, &info) != 0;
}
#else
extern char __executable_start, _end;
static int image_contains(uintptr_t v) {
    return v >= (uintptr_t)&__executable_start && v < (uintptr_t)&_end;
}
#endif

#endif

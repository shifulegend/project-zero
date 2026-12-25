#ifndef TN_PLATFORM_TN_OS_H
#define TN_PLATFORM_TN_OS_H

/*
 * Which operating system family this build targets (2026-12-25, Windows port phase 3, issue
 * #92): TN_WIN32 or TN_POSIX, exactly one of them 1. A leaf header: the platform layer includes
 * only this, and core/platform.h includes it, so the include graph has no core <-> platform
 * cycle. CMake and the cross-check script may predefine both macros.
 */

#ifndef TN_WIN32
#if defined(_WIN32) || defined(_WIN64)
#define TN_WIN32 1
#define TN_POSIX 0
#elif defined(__APPLE__) || defined(__linux__) || defined(__unix__)
#define TN_WIN32 0
#define TN_POSIX 1
#else
#error "Unsupported platform"
#endif
#endif

#endif /* TN_PLATFORM_TN_OS_H */

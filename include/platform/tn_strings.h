#ifndef TN_PLATFORM_TN_STRINGS_H
#define TN_PLATFORM_TN_STRINGS_H

/*
 * strcasecmp / strncasecmp (2026-12-25, Windows port phase 3, issue #92). They live in
 * <strings.h> on POSIX and MinGW; MSVC spells them _stricmp / _strnicmp. Include this header
 * instead of <strings.h>; the POSIX build gets <strings.h> itself, so nothing changes there.
 */

#include <string.h>

#if defined(_MSC_VER)
#define strcasecmp _stricmp
#define strncasecmp _strnicmp
#else
#include <strings.h>
#endif

#endif /* TN_PLATFORM_TN_STRINGS_H */

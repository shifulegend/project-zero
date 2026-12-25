#include "core/fs_util.h"

#include <stdio.h>
#include <string.h>

#include "platform/tn_fs.h"

void tn_mkdir_parents(const char *path) {
    if (!path) return;
    char tmp[4096];
    size_t n = strlen(path);
    if (n == 0 || n >= sizeof(tmp)) return;
    memcpy(tmp, path, n + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        (void)tn_fs_mkdir(tmp, 0700);
        *p = '/';
    }
}

#include "threading/cpuinfo_cores.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    int phys[TN_CPUINFO_MAX_CORES];
    int core[TN_CPUINFO_MAX_CORES];
    int count;
} CoreSet;

/* Set *cur to the number after the ':' of `line`; unchanged when the line has no ':'. */
static void read_field(const char *line, int *cur) {
    const char *p = strchr(line, ':');
    if (p) *cur = (int)strtol(p + 1, NULL, 10);
}

/* Record (phys, core) unless a half is negative, the set is full or the pair is already there. */
static void coreset_add(CoreSet *s, int phys, int core) {
    if (phys < 0 || core < 0 || s->count >= TN_CPUINFO_MAX_CORES) return;
    for (int i = 0; i < s->count; i++)
        if (s->phys[i] == phys && s->core[i] == core) return;
    s->phys[s->count] = phys;
    s->core[s->count] = core;
    s->count++;
}

int tn_cpuinfo_core_count(FILE *f) {
    CoreSet set;
    set.count    = 0;
    int cur_phys = -1, cur_core = -1;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "physical id", 11) == 0) {
            read_field(line, &cur_phys);
        } else if (strncmp(line, "core id", 7) == 0) {
            read_field(line, &cur_core);
            coreset_add(&set, cur_phys, cur_core);
            cur_phys = -1;
            cur_core = -1;
        }
    }
    return set.count;
}

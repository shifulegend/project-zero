#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>

#include "agent/agent_loop.h"

/* PROJECT_ZERO_AGENT_AUTO_APPROVE set to 1/true/Y/T (any case for the letters) skips the prompt. */
static int auto_approve_enabled(void) {
    const char *v = getenv("PROJECT_ZERO_AGENT_AUTO_APPROVE");
    if (!v) return 0;
    int c = tolower((unsigned char)v[0]);
    return v[0] == '1' || c == 'y' || c == 't';
}

/* First character of the answer line; the rest of the line is consumed. */
static int read_answer(void) {
    int c = getchar();
    int r = c;
    while (r != '\n' && r != EOF) r = getchar();
    return c;
}

int user_approval_prompt(const char *cmd) {
    if (!cmd) return 0;
    if (auto_approve_enabled()) {
        printf("\n\033[1;33m[AGENT] Auto-approving (env PROJECT_ZERO_AGENT_AUTO_APPROVE=1)\033[0m "
               "%s\n",
               cmd);
        return 1;
    }
    printf("\n\033[1;33m[AGENT] About to execute:\033[0m %s\n", cmd);
    printf("Allow? [y/N]: ");
    fflush(stdout);
    int c = read_answer();
    return c == 'y' || c == 'Y';
}

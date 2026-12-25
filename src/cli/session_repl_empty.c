/* The prompt of a session with no model yet (issue #153): pick one with /catalog and /use, then
 * the ordinary REPL takes over. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli/catalog_repl.h"
#include "cli/model_pull.h"
#include "cli/repl.h"
#include "cli/session.h"

#define EMPTY_LINE_BUF 4096

static void print_help(void) {
    printf("Commands:\n");
    printf("  /models             Show downloaded models and the model families\n");
    printf("  /catalog [term]     Downloadable models: a family, words, or a number or id for\n"
           "                      one model's card (--all: also the hidden ones)\n");
    printf("  /pull <number|id>   Download a model\n");
    printf("  /use <number|id>    Chat with a model (downloads it first if needed); also takes\n"
           "                      owner/repo[:quant] or a .gguf path\n");
    printf("  /quit               Leave\n");
}

/* /use: loads the model `what` names. 1 when the session now has it. */
static int use_model(PzSession *ses, const CatListing *l, const char *what) {
    char path[sizeof(ses->picked_model)], err[96];
    while (*what == ' ' || *what == '\t') what++;
    if (!*what) {
        printf("[Use] usage: /use <number|id>  (see /catalog)\n");
        return 0;
    }
    const char *target = catalog_repl_target(l, what, "use", err, sizeof(err));
    if (!target) {
        printf("[Use] %s\n", err);
        return 0;
    }
    int rc = pz_model_target(target, path, sizeof(path));
    fflush(stdout);
    if (rc == 0) rc = session_load_runtime(ses, path);
    if (rc != 0) printf("[Use] No model loaded. Pick another one, or try again.\n");
    return rc == 0;
}

/* One line before there is a model. 1 = a model is loaded, -1 = leave. */
static int run_line(PzSession *ses, CatListing *l, const char *line) {
    if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) return -1;
    if (strcmp(line, "/help") == 0)
        print_help();
    else if (strcmp(line, "/models") == 0)
        catalog_repl_models();
    else if (strcmp(line, "/catalog") == 0 || strncmp(line, "/catalog ", 9) == 0)
        catalog_repl_catalog(l, line + 8);
    else if (strcmp(line, "/pull") == 0 || strncmp(line, "/pull ", 6) == 0)
        catalog_repl_pull_only(l, line + 5);
    else if (strcmp(line, "/use") == 0 || strncmp(line, "/use ", 5) == 0)
        return use_model(ses, l, line + 4);
    else if (repl_is_command_line(line))
        printf("That command needs a model, or does not exist. Type /help.\n");
    else if (line[0])
        printf("No model loaded yet. Type /catalog, then /use <number>.\n");
    return 0;
}

/* 1 when a model was loaded, 0 when the user left. */
static int pick_loop(PzSession *ses) {
    CatListing listing;
    memset(&listing, 0, sizeof(listing));
    char line[EMPTY_LINE_BUF];
    printf("\n--- No model loaded ---\n");
    printf("Type /catalog to see models, /use <number|id> to start chatting, /help for more.\n");
    for (;;) {
        printf("\n> ");
        fflush(stdout);
        if (!fgets(line, (int)sizeof(line), stdin)) return 0;
        line[strcspn(line, "\n")] = '\0';
        int r                     = run_line(ses, &listing, line);
        if (r != 0) return r > 0;
    }
}

void session_run_empty_repl(PzSession *ses) {
    if (pick_loop(ses)) session_execute(ses); /* no --prompt, no --server: the REPL */
}

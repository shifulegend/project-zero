#ifndef TN_CLI_SESSION_MTP_H
#define TN_CLI_SESSION_MTP_H

#include "cli/session.h"

/* --mtp: loads the model's MTP block. Returns 1 (message printed) when the flag cannot be honoured
 * for this model or run, 0 otherwise (also when --mtp is absent). */
int session_load_mtp(PzSession *ses);

/* One-shot greedy generation through the MTP loop; prints the pieces to stdout. */
void session_run_mtp(PzSession *ses);

#endif /* TN_CLI_SESSION_MTP_H */

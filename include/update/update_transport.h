#ifndef TN_UPDATE_UPDATE_TRANSPORT_H
#define TN_UPDATE_UPDATE_TRANSPORT_H

/* The default update transport (UpdateFetchFn): runs `curl` over HTTPS with a time and size
 * limit and returns 0 with a malloc'd, NUL-terminated body, or -1 (body NULL) on any failure.
 * Always fails where processes cannot be spawned. */
int update_curl_fetch(const char *url, int timeout_s, const char *ua, char **body);

#endif

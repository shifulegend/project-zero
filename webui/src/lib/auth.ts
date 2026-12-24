// API-key handling for servers started with --api-key. The page itself loads without a key (a
// browser cannot send one on navigation); every /v1/ call carries the key kept in sessionStorage,
// and a 401 asks for it once and retries.

const STORAGE_KEY = 'pz_api_key';

function storedKey(): string {
  try {
    return window.sessionStorage.getItem(STORAGE_KEY) ?? '';
  } catch {
    return '';
  }
}

function storeKey(key: string): void {
  try {
    window.sessionStorage.setItem(STORAGE_KEY, key);
  } catch {
    // Storage blocked: the key is asked for again on the next 401.
  }
}

function withKey(init: RequestInit | undefined, key: string): RequestInit {
  if (!key) return init ?? {};
  const headers = new Headers(init?.headers);
  headers.set('Authorization', `Bearer ${key}`);
  return { ...init, headers };
}

/** fetch() for the server's own /v1/ routes: sends the stored API key; on a 401 asks for one. */
export async function authFetch(url: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(url, withKey(init, storedKey()));
  if (res.status !== 401) return res;
  const entered = window.prompt('This server needs an API key (the --api-key value):');
  if (!entered) return res;
  storeKey(entered.trim());
  return fetch(url, withKey(init, entered.trim()));
}

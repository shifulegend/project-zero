// The life of one in-flight generation, so Stop and New chat work in every phase: while the
// request is connecting or queued, during prefill (no request id yet), and while tokens stream.
//
//   idle -> running -> cancelling -> idle
//
// stop() aborts the HTTP request at once. When the server's request id is known (or arrives
// later), it is also sent to the cancel route so the server frees its compute right away instead
// of waiting for the next failed write.

export interface CancellableStream {
  id: Promise<string | null>;
  abort: () => void;
}

export type GenerationPhase = 'idle' | 'running' | 'cancelling';

export class GenerationSession {
  private phase: GenerationPhase = 'idle';
  private requestId: string | null = null;
  private stream: CancellableStream | null = null;

  constructor(private readonly cancelOnServer: (id: string) => Promise<void>) {}

  get state(): GenerationPhase {
    return this.phase;
  }

  /** Track a stream that was just started. */
  begin(stream: CancellableStream): void {
    this.phase = 'running';
    this.requestId = null;
    this.stream = stream;
    void stream.id.then((id) => {
      if (this.stream !== stream) return; // a later generation owns the session now
      this.requestId = id;
      if (this.phase === 'cancelling' && id) void this.cancelOnServer(id);
    });
  }

  /** Cancel whatever phase the generation is in. Safe to call when idle or twice. */
  stop(): void {
    if (this.phase !== 'running' || !this.stream) return;
    this.phase = 'cancelling';
    const id = this.requestId;
    this.stream.abort();
    if (id) void this.cancelOnServer(id);
  }

  /** The stream finished, failed or was cancelled: back to idle. */
  end(): void {
    this.phase = 'idle';
    this.requestId = null;
    this.stream = null;
  }
}

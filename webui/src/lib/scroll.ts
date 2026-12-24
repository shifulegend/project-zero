// Auto-scroll while a reply streams must not fight a reader who scrolled up: follow the
// stream only while the view is already at (or within a few lines of) the bottom.

/** How close to the bottom, in pixels, still counts as "following" the stream. */
export const BOTTOM_THRESHOLD_PX = 48;

export interface ScrollMetrics {
  scrollHeight: number;
  scrollTop: number;
  clientHeight: number;
}

/** True when the scroll position is within `threshold` pixels of the end of the content. */
export function isNearBottom(m: ScrollMetrics, threshold = BOTTOM_THRESHOLD_PX): boolean {
  return m.scrollHeight - m.scrollTop - m.clientHeight < threshold;
}

// Black or white text, whichever reads better on the given "#rrggbb" background.
export function textOn(hex: string): string {
  const n = parseInt(hex.slice(1), 16)
  const luminance = 0.299 * (n >> 16) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255)
  return luminance > 150 ? '#111' : '#fff'
}

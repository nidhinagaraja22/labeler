import { useEffect } from 'react'
import { api } from './api'

// A pause longer than this is treated as the user being away, not working.
const IDLE_MS = 15_000

/**
 * Measures the effort spent on one image and reports it when the user leaves:
 * active time, mouse clicks and key presses.
 *
 * Active time is the sum of gaps between consecutive inputs, leaving out any
 * gap longer than IDLE_MS. So thinking for a few seconds counts, a coffee
 * break doesn't, and no interval timer is needed.
 */
export function useWorkTimer(imageId: number) {
  useEffect(() => {
    let active = 0
    let clicks = 0
    let keys = 0
    let last = performance.now()

    const touch = () => {
      const now = performance.now()
      if (now - last < IDLE_MS) active += now - last
      last = now
    }
    const onClick = () => {
      touch()
      clicks++
    }
    const onKey = (e: KeyboardEvent) => {
      touch()
      // a held key repeats, and Shift/Ctrl/Alt/Cmd on their own are not an action
      const modifier = ['Shift', 'Control', 'Alt', 'Meta'].includes(e.key)
      if (!e.repeat && !modifier) keys++
    }
    const report = () => {
      touch()
      if (clicks + keys === 0) return // image was only looked at
      api.logSession(imageId, { active_ms: Math.round(active), clicks, keys }).catch(() => {})
      active = clicks = keys = 0
    }

    // capture phase, so inputs are counted even if a handler stops them
    window.addEventListener('mousedown', onClick, true)
    window.addEventListener('keydown', onKey, true)
    window.addEventListener('mousemove', touch, true)
    window.addEventListener('wheel', touch, true)
    window.addEventListener('pagehide', report)
    return () => {
      window.removeEventListener('mousedown', onClick, true)
      window.removeEventListener('keydown', onKey, true)
      window.removeEventListener('mousemove', touch, true)
      window.removeEventListener('wheel', touch, true)
      window.removeEventListener('pagehide', report)
      report()
    }
  }, [imageId])
}

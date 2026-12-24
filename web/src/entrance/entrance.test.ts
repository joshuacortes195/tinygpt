import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { playEntrance, shouldPlay } from './entrance'
import { STEPS, TITLE } from './words'

const layer = () => document.querySelector('.entrance')
let reduced = false

beforeEach(() => {
  vi.useFakeTimers()
  sessionStorage.clear()
  window.history.replaceState(null, '', '/')
  reduced = false
  // jsdom has no animations and no media queries, so these stand in
  vi.stubGlobal('matchMedia', () => ({ matches: reduced }))
  Element.prototype.animate = vi.fn(() => ({}) as Animation)
  Element.prototype.getAnimations = () => []
})
afterEach(() => {
  document.body.innerHTML = ''
  document.documentElement.removeAttribute('data-entering')
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

// counts listeners so nothing can stay behind on the window
function countListeners() {
  let open = 0
  const add = vi.spyOn(window, 'addEventListener').mockImplementation(() => void open++)
  const remove = vi.spyOn(window, 'removeEventListener').mockImplementation(() => void open--)
  return { left: () => open, restore: () => (add.mockRestore(), remove.mockRestore()) }
}

describe('shouldPlay', () => {
  it('plays once per session', () => {
    expect(shouldPlay()).toBe(true)
    expect(shouldPlay()).toBe(false)
  })

  it.each(['/#/compare', '/#/build', '/?mock=1', '/?backend=wasm'])('stays out of the way of %s', (url) => {
    window.history.replaceState(null, '', url)
    expect(shouldPlay()).toBe(false)
    // and the next plain visit still gets it
    window.history.replaceState(null, '', '/')
    expect(shouldPlay()).toBe(true)
  })

  it('does not play with reduced motion', () => {
    reduced = true
    expect(shouldPlay()).toBe(false)
  })

  it('does not play when it can not remember that it did', () => {
    vi.stubGlobal('sessionStorage', { getItem: () => { throw new Error('blocked') } })
    expect(shouldPlay()).toBe(false)
  })
})

describe('playEntrance', () => {
  it('is hidden from screen readers and gone when it is done', () => {
    const listeners = countListeners()
    playEntrance()
    expect(layer()).toHaveAttribute('aria-hidden', 'true')
    expect(document.documentElement).toHaveAttribute('data-entering')
    vi.advanceTimersByTime(2500)
    expect(layer()).toBeNull()
    expect(document.documentElement).not.toHaveAttribute('data-entering')
    expect(listeners.left()).toBe(0)
    listeners.restore()
    expect(vi.getTimerCount()).toBe(0)
  })

  it.each(['keydown', 'wheel', 'touchmove', 'pointerdown'])('ends right away on %s', (name) => {
    playEntrance()
    vi.advanceTimersByTime(300)
    const event = new Event(name, { bubbles: true, cancelable: true })
    document.body.dispatchEvent(event)
    // the key or scroll itself still goes to the page
    expect(event.defaultPrevented).toBe(false)
    expect(document.documentElement).not.toHaveAttribute('data-entering')
    vi.advanceTimersByTime(130)
    expect(layer()).toBeNull()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('a tap on the covered page does not press what is under it, the next one does', () => {
    const button = document.body.appendChild(document.createElement('button'))
    const pressed = vi.fn()
    button.addEventListener('click', pressed)
    playEntrance()
    layer()!.dispatchEvent(new Event('pointerdown', { bubbles: true }))
    button.click()
    expect(pressed).not.toHaveBeenCalled()
    button.click()
    expect(pressed).toHaveBeenCalledTimes(1)
  })

  it('leaves the page alone when it breaks', () => {
    Element.prototype.animate = () => {
      throw new Error('no animations')
    }
    expect(() => playEntrance()).not.toThrow()
    expect(layer()).toBeNull()
    expect(document.documentElement).not.toHaveAttribute('data-entering')
  })
})

describe('the words', () => {
  it('spell the title, and every pick is one of the real guesses', () => {
    expect(STEPS.map((s) => s.pick).join(' ')).toBe(TITLE)
    for (const { pick, guesses } of STEPS) {
      expect(guesses.map(([text]) => text)).toContain(pick)
      // most likely first
      expect(guesses.every(([, chance], i) => i === 0 || chance <= guesses[i - 1][1])).toBe(true)
    }
  })
})

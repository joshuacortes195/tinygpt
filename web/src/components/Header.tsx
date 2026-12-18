import { GithubLogoIcon, MoonIcon, SunIcon } from '@phosphor-icons/react'
import { useEffect, useRef, useState } from 'react'
import { REPO_URL } from '../lib/links'
import { GlidePill, IconSwap } from '../ui'

export type Page = 'try' | 'compare' | 'build'

const LINKS: { page: Page; label: string; href: string }[] = [
  { page: 'try', label: 'Try it', href: '#/' },
  { page: 'compare', label: 'Compare', href: '#/compare' },
  { page: 'build', label: 'How I built it', href: '#/build' },
]

// reads the theme the page started with
function currentTheme(): 'light' | 'dark' {
  return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light'
}

export function Header({ page }: { page: Page }) {
  const [theme, setTheme] = useState<'light' | 'dark'>(currentTheme)
  // the row of page links, the glide pill slides between them
  const nav = useRef<HTMLElement>(null)

  // applies the theme and remembers the choice for next visit
  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  // marks the nav when there are more links off to the right, the css fades that edge
  useEffect(() => {
    const el = nav.current
    if (!el) return
    // more to scroll when the content is wider than the box and we aren't at the end yet
    const update = () => {
      el.dataset.more = el.scrollWidth - el.clientWidth - el.scrollLeft > 1 ? 'true' : 'false'
    }
    update()
    el.addEventListener('scroll', update, { passive: true })
    // a resize can change how much fits, so check again
    const observer = new ResizeObserver(update)
    observer.observe(el)
    return () => {
      el.removeEventListener('scroll', update)
      observer.disconnect()
    }
  }, [])

  function toggleTheme() {
    const next = theme === 'dark' ? 'light' : 'dark'
    setTheme(next)
    try {
      localStorage.setItem('theme', next)
    } catch {
      // private mode can block storage, the toggle still works for this visit
    }
  }

  return (
    <header className="sticky top-0 z-20 border-b border-border bg-bg/90 backdrop-blur">
      <div className="frame flex h-14 items-center gap-2 !pb-0 sm:gap-6">
        {/* site name with a little tomato dot next to it */}
        <a href="#/" className="inline-flex min-h-11 shrink-0 items-center gap-2 font-[family-name:var(--font-display)] text-xl font-medium tracking-tight">
          <span className="h-2.5 w-2.5 rounded-full bg-accent" aria-hidden="true" />
          TinyGPT
        </a>

        {/* page links, they scroll sideways on very small phones */}
        <nav ref={nav} aria-label="Pages" className="nav-fade glide-host relative -mx-1 flex min-w-0 flex-1 gap-1 overflow-x-auto px-1">
          {/* the pill that slides under the page you are on */}
          <GlidePill hostRef={nav} activeKey={page} />
          {LINKS.map((link) => (
            <a
              key={link.page}
              href={link.href}
              aria-current={page === link.page ? 'page' : undefined}
              className={`flex h-14 shrink-0 items-center border-b-2 px-2.5 text-[0.9375rem] font-medium transition-colors sm:px-3 ${
                page === link.page ? 'border-accent text-text' : 'border-transparent text-muted hover:text-text'
              }`}
            >
              {link.label}
            </a>
          ))}
        </nav>

        {/* a link that looks like a button, so it gets the press pulse too */}
        <a href={REPO_URL} data-press className="btn btn-ghost w-11 shrink-0 px-0" aria-label="Source code on GitHub">
          <GithubLogoIcon size={20} />
        </a>
        <button
          type="button"
          onClick={toggleTheme}
          className="btn btn-ghost w-11 shrink-0 px-0"
          aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
        >
          {/* sun and moon cross fade when the theme flips */}
          <IconSwap swapKey={theme}>{theme === 'dark' ? <SunIcon size={20} /> : <MoonIcon size={20} />}</IconSwap>
        </button>
      </div>
    </header>
  )
}

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import { playEntrance, shouldPlay } from './entrance/entrance'
import { installInteractions } from './ui'

// turns on the press pulse, magnetic buttons and toggle squash for the whole site
installInteractions()

// the way in goes on top first, the page renders underneath it right away
if (shouldPlay()) playEntrance()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

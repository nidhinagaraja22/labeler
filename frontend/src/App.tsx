import { useEffect, useState } from 'react'
import Annotate from './pages/Annotate'
import ProjectPage from './pages/ProjectPage'
import Projects from './pages/Projects'
import StatsPage from './pages/StatsPage'

// Screens are addressed by the URL hash so reload and back/forward work:
//   #/            project list
//   #/p/3         one project
//   #/p/3/i/17    annotating image 17
//   #/stats       effort numbers
function useHash() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const update = () => setHash(location.hash)
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])
  return hash
}

export default function App() {
  const hash = useHash()
  if (hash === '#/stats') return <StatsPage />
  const match = hash.match(/^#\/p\/(\d+)(?:\/i\/(\d+))?/)
  if (!match) return <Projects />
  const projectId = Number(match[1])
  if (!match[2]) return <ProjectPage projectId={projectId} />
  return <Annotate projectId={projectId} imageId={Number(match[2])} />
}

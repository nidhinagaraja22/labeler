import { type FormEvent, useEffect, useState } from 'react'
import { api, type Project } from '../api'

export default function Projects() {
  const [projects, setProjects] = useState<Project[] | null>(null)
  const [name, setName] = useState('')
  const [labels, setLabels] = useState('')
  const [assist, setAssist] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    api.projects().then(setProjects, (err) => setError(err.message))
  }, [])

  async function create(e: FormEvent) {
    e.preventDefault()
    setError('')
    try {
      const project = await api.createProject(name, labels.split(','), assist)
      location.hash = `#/p/${project.id}`
    } catch (err) {
      setError((err as Error).message)
    }
  }

  async function remove(project: Project) {
    const warning = `Delete "${project.name}" with its ${project.image_count} images and all annotations?`
    if (!confirm(warning)) return
    await api.deleteProject(project.id)
    setProjects((list) => list!.filter((p) => p.id !== project.id))
  }

  return (
    <main className="page">
      <div className="row">
        <h1 className="grow">Labeler</h1>
        <a href="#/stats">Effort stats</a>
      </div>

      <form className="card row wrap" onSubmit={create}>
        <input
          required
          placeholder="Project name"
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        <input
          className="grow"
          placeholder="Labels, comma separated (e.g. person, car, dog)"
          value={labels}
          onChange={(e) => setLabels(e.target.value)}
        />
        <label className="row" title="Switch off to label by hand only, as the baseline for measuring effort">
          <input type="checkbox" checked={assist} onChange={(e) => setAssist(e.target.checked)} />
          AI assistance
        </label>
        <button className="primary">Create project</button>
      </form>
      {error && <p className="error">{error}</p>}

      {projects?.length === 0 && <p className="muted">No projects yet.</p>}
      <ul className="project-list">
        {projects?.map((p) => (
          <li key={p.id} className="card row">
            <a className="grow" href={`#/p/${p.id}`}>
              <strong>{p.name}</strong>
              <span className="muted">
                {p.done_count} of {p.image_count} images done · {p.labels.length} labels
                {!p.assist && ' · manual only'}
              </span>
            </a>
            <progress value={p.done_count} max={p.image_count || 1} />
            <button className="ghost" onClick={() => remove(p)}>
              Delete
            </button>
          </li>
        ))}
      </ul>
    </main>
  )
}

import { useEffect, useState } from 'react'
import { api, type Effort, type Outcome, type Stats } from '../api'

const dash = '–'
const seconds = (v: number | null) => (v == null ? dash : `${v.toFixed(1)} s`)
const number = (v: number | null) => (v == null ? dash : v.toFixed(1))
const percent = (v: number | null) => (v == null ? dash : `${v > 0 ? '−' : '+'}${Math.abs(v)}%`)

function outcome(o: Outcome) {
  const total = o.kept + o.edited + o.rejected
  if (!total) return dash
  const share = (n: number) => `${Math.round((n / total) * 100)}%`
  return `${share(o.kept)} / ${share(o.edited)} / ${share(o.rejected)} of ${total}`
}

function EffortCells({ effort }: { effort: Effort }) {
  return (
    <>
      <td>{effort.images}</td>
      <td>{effort.objects}</td>
      <td>{seconds(effort.seconds_per_image)}</td>
      <td>{seconds(effort.seconds_per_object)}</td>
      <td>{number(effort.actions_per_object)}</td>
    </>
  )
}

export default function StatsPage() {
  const [stats, setStats] = useState<Stats | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    api.stats().then(setStats, (err) => setError(err.message))
  }, [])

  if (!stats) return <main className="page">{error && <p className="error">{error}</p>}</main>

  const { manual, assisted, saved_percent: saved } = stats.comparison
  const comparable = manual.images > 0 && assisted.images > 0

  return (
    <main className="page">
      <a href="#/">← Projects</a>
      <h1>Effort</h1>
      <p className="muted">
        Counted over images marked done. Time is active time: gaps of more than 15 seconds without
        input are left out. An action is a mouse click or a key press.
      </p>

      <section className="card">
        <h2>Manual vs assisted</h2>
        <table>
          <thead>
            <tr>
              <th>Mode</th>
              <th>Images</th>
              <th>Objects</th>
              <th>Time / image</th>
              <th>Time / object</th>
              <th>Actions / object</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Manual</td>
              <EffortCells effort={manual} />
            </tr>
            <tr>
              <td>Assisted</td>
              <EffortCells effort={assisted} />
            </tr>
            <tr className="total">
              <td>Change with assistance</td>
              <td />
              <td />
              <td>{percent(saved.seconds_per_image)}</td>
              <td>{percent(saved.seconds_per_object)}</td>
              <td>{percent(saved.actions_per_object)}</td>
            </tr>
          </tbody>
        </table>
        <p className="muted">
          {comparable
            ? 'Only a fair comparison if both modes covered the same images, labelled by people of similar experience.'
            : 'Needs at least one finished image in a manual project and one in an assisted project.'}
        </p>
      </section>

      <section className="card">
        <h2>By project</h2>
        <table>
          <thead>
            <tr>
              <th>Project</th>
              <th>Mode</th>
              <th>Images</th>
              <th>Objects</th>
              <th>Time / image</th>
              <th>Time / object</th>
              <th>Actions / object</th>
              <th title="kept as suggested / corrected / deleted">AI boxes</th>
              <th title="kept as suggested / corrected / deleted">AI masks</th>
            </tr>
          </thead>
          <tbody>
            {stats.projects.map((p) => (
              <tr key={p.project.id}>
                <td>
                  <a href={`#/p/${p.project.id}`}>{p.project.name}</a>
                </td>
                <td title={p.mixed_modes ? 'AI assistance was switched part-way through, so this project is left out of the comparison above' : undefined}>
                  {p.mixed_modes ? 'Mixed' : p.project.assist ? 'Assisted' : 'Manual'}
                </td>
                <EffortCells effort={p.effort} />
                <td>{outcome(p.suggestions.detector)}</td>
                <td>{outcome(p.suggestions.sam)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">AI columns read: kept as suggested / corrected / deleted.</p>
      </section>
    </main>
  )
}

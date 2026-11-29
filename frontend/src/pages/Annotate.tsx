import { useEffect, useRef, useState } from 'react'
import { api, DEFAULT_CONF, isOpenVocab, type Annotation, type ImageInfo, type Point, type Project } from '../api'
import { textOn } from '../color'
import Canvas, { type Tool } from '../components/Canvas'
import { useWorkTimer } from '../useWorkTimer'

type Seg = {
  points: Point[]
  labels: number[]
  box: [Point, Point] | null
  polygon: Point[] | null
  score: number
}

const NO_SEG: Seg = { points: [], labels: [], box: null, polygon: null, score: 0 }

// One step that Ctrl+Z can take back.
type Undo =
  | { kind: 'remove'; id: number } // a shape was created: delete it again
  | { kind: 'restore'; before: Annotation } // a shape was changed: put the old version back
  | { kind: 'recreate'; before: Annotation } // a shape was deleted: bring it back

const MAX_UNDO = 100

const TOOLS: { id: Tool; key: string; name: string; hint: string }[] = [
  {
    id: 'select',
    key: 'V',
    name: 'Select',
    hint: 'Click a shape to select it. Drag to move, drag handles to reshape, double-click a polygon point to remove it. Delete removes the shape.',
  },
  { id: 'box', key: 'B', name: 'Box', hint: 'Drag to draw a box.' },
  {
    id: 'polygon',
    key: 'P',
    name: 'Polygon',
    hint: 'Click to add points. Enter or a click on the first point closes the shape. Esc cancels.',
  },
  {
    id: 'segment',
    key: 'S',
    name: 'AI segment',
    hint: 'Click an object, or drag a box around it. Click again to add to the mask, right-click to cut away. Enter keeps it, Backspace undoes a click, Esc cancels.',
  },
]

const SOURCE_NAME = { manual: 'manual', detector: 'AI box', sam: 'AI mask' }

export default function Annotate({ projectId, imageId }: { projectId: number; imageId: number }) {
  const [project, setProject] = useState<Project | null>(null)
  const [images, setImages] = useState<ImageInfo[]>([])
  const [bitmap, setBitmap] = useState<HTMLImageElement | null>(null)
  const [annotations, setAnnotations] = useState<Annotation[]>([])
  const [tool, setTool] = useState<Tool>('select')
  const [labelId, setLabelId] = useState<number | null>(null)
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [seg, setSeg] = useState<Seg>(NO_SEG)
  const [conf, setConf] = useState(DEFAULT_CONF)
  const [skipped, setSkipped] = useState<Record<string, number>>({})
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState('')
  const [error, setError] = useState('')
  const [rev, setRev] = useState(0)
  // Each segment request gets a number; a reply is used only if it is still
  // the newest, so a slow answer can't overwrite a later click.
  const segRequest = useRef(0)
  // Undo steps for the image on screen, newest last.
  const history = useRef<Undo[]>([])
  // Undo steps run one after another. Each talks to the server, and a second
  // Ctrl+Z must not start until the first has finished: undoing a delete gives
  // the shape a new id, which the next step may need.
  const undoQueue = useRef(Promise.resolve())
  // The latest annotations, readable from handlers that were created a render ago.
  const latest = useRef<Annotation[]>([])
  latest.current = annotations
  // The image on screen right now. A save started on one image can finish
  // after the user has moved to the next; its result must not be added there.
  const shown = useRef(imageId)
  shown.current = imageId
  const stillHere = () => shown.current === imageId

  function remember(step: Undo) {
    history.current.push(step)
    if (history.current.length > MAX_UNDO) history.current.shift()
  }

  const fail = (err: unknown) => setError((err as Error).message)

  useEffect(() => {
    Promise.all([api.project(projectId), api.images(projectId)])
      .then(([p, list]) => {
        setProject(p)
        setImages(list)
        setLabelId((current) => current ?? p.labels[0]?.id ?? null)
      })
      .catch(fail)
  }, [projectId])

  useEffect(() => {
    let current = true
    setBitmap(null)
    setAnnotations([])
    setSelectedId(null)
    setSkipped({})
    setNote('')
    setError('')
    resetSeg()
    history.current = []

    api.annotations(imageId).then((list) => current && setAnnotations(list), fail)

    const img = new Image()
    img.onload = () => current && setBitmap(img)
    img.onerror = () => current && setError('Could not load the image.')
    img.src = api.fileUrl(imageId)

    return () => {
      current = false
    }
  }, [imageId])

  const assist = project?.assist ?? false
  useEffect(() => {
    // Encode the image for the segmenter now, so the first click is fast.
    // If this fails the segment call will report the same problem.
    if (assist) api.prepare(imageId).catch(() => {})
  }, [imageId, assist])

  useWorkTimer(imageId)

  function resetSeg() {
    segRequest.current++
    setSeg(NO_SEG)
  }

  function pickTool(next: Tool) {
    setTool(next)
    setError('')
    resetSeg()
    if (next !== 'select') setSelectedId(null)
  }

  async function reloadProject() {
    const p = await api.project(projectId)
    setProject(p)
    return p
  }

  async function create(kind: 'box' | 'polygon', points: Point[], extra: Partial<Annotation> = {}) {
    if (labelId == null) {
      setError('Add a label to the project before annotating.')
      return false
    }
    try {
      const ann = await api.createAnnotation(imageId, { label_id: labelId, kind, points, ...extra })
      if (!stillHere()) return true
      setAnnotations((list) => [...list, ann])
      remember({ kind: 'remove', id: ann.id })
      setError('')
      return true
    } catch (err) {
      fail(err)
      return false
    }
  }

  async function change(id: number, points: Point[]) {
    const before = latest.current.find((a) => a.id === id)
    try {
      const ann = await api.updateAnnotation(id, { points })
      setAnnotations((list) => list.map((a) => (a.id === id ? ann : a)))
      if (before) remember({ kind: 'restore', before })
      setError('')
    } catch (err) {
      fail(err)
    } finally {
      setRev((r) => r + 1)
    }
  }

  async function relabel(id: number, newLabelId: number) {
    const before = latest.current.find((a) => a.id === id)
    if (!before || before.label_id === newLabelId) return
    try {
      const ann = await api.updateAnnotation(id, { label_id: newLabelId })
      setAnnotations((list) => list.map((a) => (a.id === id ? ann : a)))
      remember({ kind: 'restore', before })
    } catch (err) {
      fail(err)
    }
  }

  async function remove(id: number) {
    const before = latest.current.find((a) => a.id === id)
    try {
      await api.deleteAnnotation(id)
      setAnnotations((list) => list.filter((a) => a.id !== id))
      if (before) remember({ kind: 'recreate', before })
      if (selectedId === id) setSelectedId(null)
    } catch (err) {
      fail(err)
    }
  }

  function undo() {
    undoQueue.current = undoQueue.current.then(undoStep)
  }

  async function undoStep() {
    const step = history.current.pop()
    if (!step) return
    try {
      if (step.kind === 'remove') {
        await api.deleteAnnotation(step.id)
        setAnnotations((list) => list.filter((a) => a.id !== step.id))
        if (selectedId === step.id) setSelectedId(null)
      } else if (step.kind === 'restore') {
        const { id, points, label_id, edited } = step.before
        const ann = await api.updateAnnotation(id, { points, label_id, edited })
        setAnnotations((list) => list.map((a) => (a.id === id ? ann : a)))
      } else {
        const { id: oldId, label_id, kind, points, source, score, edited } = step.before
        const ann = await api.createAnnotation(imageId, {
          label_id, kind, points, source, score, edited, undo_reject: true,
        })
        if (!stillHere()) return
        setAnnotations((list) => [...list, ann])
        // The shape came back under a new id. Earlier steps still point at the old one.
        for (const earlier of history.current) {
          if (earlier.kind === 'remove' && earlier.id === oldId) earlier.id = ann.id
          if (earlier.kind !== 'remove' && earlier.before.id === oldId) {
            earlier.before = { ...earlier.before, id: ann.id }
          }
        }
      }
      setError('')
    } catch (err) {
      fail(err)
    } finally {
      setRev((r) => r + 1)
    }
  }

  async function detect() {
    setBusy(true)
    setError('')
    try {
      const out = await api.detect(imageId, conf)
      const list = await api.annotations(imageId)
      if (!stillHere()) return
      setAnnotations(list)
      setSkipped(out.skipped)
      setNote(`AI added ${out.annotations.length} boxes.`)
      setSelectedId(null)
      // detection replaces many shapes at once; earlier steps no longer line up with them
      history.current = []
    } catch (err) {
      fail(err)
    } finally {
      setBusy(false)
    }
  }

  async function addSkippedLabels() {
    setBusy(true)
    try {
      for (const name of Object.keys(skipped)) await api.addLabel(projectId, name)
      await reloadProject()
    } catch (err) {
      fail(err)
    } finally {
      setBusy(false)
    }
    await detect()
  }

  async function runSegment(points: Point[], labels: number[], box: Seg['box']) {
    const request = ++segRequest.current
    if (!box && !labels.includes(1)) {
      setSeg(NO_SEG)
      return
    }
    setSeg((s) => ({ ...s, points, labels, box }))
    try {
      const out = await api.segment(imageId, points, labels, box && box.flat())
      if (request !== segRequest.current) return
      setSeg({ points, labels, box, polygon: out.points, score: out.score })
      setError('')
    } catch (err) {
      if (request === segRequest.current) fail(err)
    }
  }

  function segClick(point: Point, positive: boolean) {
    // a "not this" click means nothing until something has been picked
    if (!positive && !seg.box && !seg.labels.includes(1)) return
    runSegment([...seg.points, point], [...seg.labels, positive ? 1 : 0], seg.box)
  }

  // A box starts a new mask; clicks made after it refine that mask.
  const segBox = (box: [Point, Point]) => runSegment([], [], box)

  // Backspace takes back the last click, and after the clicks, the box.
  function segStepBack() {
    if (seg.points.length) runSegment(seg.points.slice(0, -1), seg.labels.slice(0, -1), seg.box)
    else resetSeg()
  }

  async function acceptSeg() {
    if (!seg.polygon) return
    // if saving fails the mask stays on screen, so the clicks aren't lost
    const saved = await create('polygon', seg.polygon, { source: 'sam', score: seg.score })
    if (saved) resetSeg()
  }

  // a manual-only project has no AI tool
  const tools = assist ? TOOLS : TOOLS.filter((t) => t.id !== 'segment')

  const index = images.findIndex((image) => image.id === imageId)
  const image = images[index]

  function go(step: number) {
    const target = images[index + step]
    if (target) location.hash = `#/p/${projectId}/i/${target.id}`
  }

  async function setDone(done: boolean) {
    try {
      const updated = await api.setDone(imageId, done)
      setImages((list) => list.map((i) => (i.id === imageId ? updated : i)))
    } catch (err) {
      fail(err)
    }
  }

  async function doneAndNext() {
    await setDone(true)
    if (index < images.length - 1) go(1)
    else location.hash = `#/p/${projectId}`
  }

  // Re-registered on every render so the handler always sees current state.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const target = e.target as HTMLElement
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)) return
      if (e.metaKey || e.ctrlKey) {
        if (e.key.toLowerCase() === 'z' && !e.shiftKey) {
          e.preventDefault()
          undo()
        }
        return
      }

      const toolForKey = tools.find((t) => t.key.toLowerCase() === e.key.toLowerCase())
      if (toolForKey) return pickTool(toolForKey.id)

      const digit = Number(e.key)
      if (digit >= 1 && digit <= 9) {
        const label = project?.labels[digit - 1]
        if (!label) return
        setLabelId(label.id)
        if (selectedId != null) relabel(selectedId, label.id)
        return
      }

      const segmenting = tool === 'segment' && (seg.points.length > 0 || seg.box != null)
      switch (e.key) {
        case 'Enter':
          if (segmenting) acceptSeg()
          break
        case 'Escape':
          if (segmenting) resetSeg()
          else setSelectedId(null)
          break
        case 'Backspace':
        case 'Delete':
          if (segmenting) segStepBack()
          else if (selectedId != null) remove(selectedId)
          break
        case 'ArrowLeft':
          go(-1)
          break
        case 'ArrowRight':
          go(1)
          break
        case 'n':
        case 'N':
          doneAndNext()
          break
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  if (!project) return <div className="editor">{error && <p className="error">{error}</p>}</div>

  const labelById = new Map(project.labels.map((label) => [label.id, label]))
  const activeColor = (labelId != null && labelById.get(labelId)?.color) || '#ffffff'
  const skippedNames = Object.entries(skipped).map(([name, n]) => `${name} (${n})`)

  return (
    <div className="editor">
      <header className="topbar">
        <a href={`#/p/${projectId}`}>← {project.name}</a>
        <span className="grow filename">{image?.filename}</span>
        <button disabled={index <= 0} onClick={() => go(-1)} title="Previous image (←)">
          ‹
        </button>
        <span>
          {index + 1} / {images.length}
        </span>
        <button disabled={index >= images.length - 1} onClick={() => go(1)} title="Next image (→)">
          ›
        </button>
        <button
          onMouseDown={(e) => e.preventDefault()}
          onClick={undo}
          title="Undo the last change to a shape (Ctrl+Z or Cmd+Z)"
        >
          Undo
        </button>
        <label className="row">
          <input type="checkbox" checked={image?.done ?? false} onChange={(e) => setDone(e.target.checked)} />
          done
        </label>
        <button className="primary" onClick={doneAndNext} title="Mark done and go to the next image (N)">
          Done, next
        </button>
      </header>

      <nav className="tools">
        {tools.map((t) => (
          <button
            key={t.id}
            className={tool === t.id ? 'active' : ''}
            // Don't take keyboard focus: a focused button is pressed again by
            // Enter and Space, which the editor uses for other things.
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => pickTool(t.id)}
            title={t.hint}
          >
            {t.name}
            <kbd>{t.key}</kbd>
          </button>
        ))}
      </nav>

      {bitmap ? (
        <Canvas
          bitmap={bitmap}
          annotations={annotations}
          labels={project.labels}
          tool={tool}
          color={activeColor}
          selectedId={selectedId}
          seg={seg}
          rev={rev}
          onSelect={setSelectedId}
          onCreate={create}
          onChange={change}
          onSegClick={segClick}
          onSegBox={segBox}
        />
      ) : (
        <div className="canvas" />
      )}

      <aside className="side">
        <h3>Label for new shapes</h3>
        {project.labels.length === 0 && <p className="muted">This project has no labels yet.</p>}
        <ul className="labels">
          {project.labels.map((label, i) => (
            <li key={label.id}>
              <button
                className={label.id === labelId ? 'active' : ''}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setLabelId(label.id)}
              >
                <span className="swatch" style={{ background: label.color }} />
                {label.name}
                {i < 9 && <kbd>{i + 1}</kbd>}
              </button>
            </li>
          ))}
        </ul>

        {assist && (
          <>
            <h3>AI pre-labelling</h3>
            <label className="slider">
              Minimum confidence {conf.toFixed(2)}
              <input
                type="range"
                min={0.05}
                max={0.9}
                step={0.05}
                value={conf}
                onChange={(e) => setConf(Number(e.target.value))}
              />
            </label>
            <button disabled={busy} onMouseDown={(e) => e.preventDefault()} onClick={detect}>
              {busy ? 'Working…' : 'Detect objects'}
            </button>
            <p className="muted">
              {isOpenVocab(project.detector)
                ? 'Looks for this project\'s labels by name. Plain everyday names work best; for unusual ones, lower the confidence.'
                : `Finds only the classes ${project.detector} was trained on.`}
            </p>
            {note && <p className="muted">{note}</p>}
            {skippedNames.length > 0 && (
              <p className="muted">
                Also found, but the project has no such label: {skippedNames.join(', ')}.{' '}
                <button className="link" disabled={busy} onClick={addSkippedLabels}>
                  Add these labels
                </button>
              </p>
            )}
          </>
        )}

        <h3>Objects ({annotations.length})</h3>
        <ul className="objects">
          {annotations.map((ann) => (
            <li
              key={ann.id}
              className={ann.id === selectedId ? 'active' : ''}
              onClick={() => {
                setTool('select')
                setSelectedId(ann.id)
              }}
            >
              <span className="swatch" style={{ background: labelById.get(ann.label_id)?.color }} />
              <select
                value={ann.label_id}
                onClick={(e) => e.stopPropagation()}
                onChange={(e) => relabel(ann.id, Number(e.target.value))}
              >
                {project.labels.map((label) => (
                  <option key={label.id} value={label.id}>
                    {label.name}
                  </option>
                ))}
              </select>
              <span className="muted grow">
                {SOURCE_NAME[ann.source]}
                {ann.score != null && ` ${Math.round(ann.score * 100)}%`}
                {ann.edited && ', edited'}
              </span>
              <button
                className="ghost"
                title="Delete"
                onClick={(e) => {
                  e.stopPropagation()
                  remove(ann.id)
                }}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <footer className="status">
        {error ? (
          <span className="error">{error}</span>
        ) : tool === 'segment' && seg.polygon ? (
          <span>
            Mask ready ({Math.round(seg.score * 100)}% confident). Enter keeps it as{' '}
            <b style={{ background: activeColor, color: textOn(activeColor) }}>
              {labelId != null ? labelById.get(labelId)?.name : 'no label'}
            </b>
            , click to add, right-click to cut away, Esc cancels.
          </span>
        ) : (
          <span>{TOOLS.find((t) => t.id === tool)!.hint} Scroll zooms, Space+drag pans.</span>
        )}
      </footer>
    </div>
  )
}

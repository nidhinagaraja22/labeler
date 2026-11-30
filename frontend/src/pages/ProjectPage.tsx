import { type DragEvent, type FormEvent, useCallback, useEffect, useState } from 'react'
import { api, DEFAULT_CONF, detectorName, type ExportFormat, type ImageInfo, type Label, type Project } from '../api'
import { textOn } from '../color'

export default function ProjectPage({ projectId }: { projectId: number }) {
  const [project, setProject] = useState<Project | null>(null)
  const [images, setImages] = useState<ImageInfo[]>([])
  const [detectors, setDetectors] = useState<string[]>([])
  const [newLabel, setNewLabel] = useState('')
  const [note, setNote] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [format, setFormat] = useState<ExportFormat>('coco')
  // on by default: images not marked done may still hold unchecked AI suggestions
  const [onlyDone, setOnlyDone] = useState(true)

  const reload = useCallback(async () => {
    const [p, list] = await Promise.all([api.project(projectId), api.images(projectId)])
    setProject(p)
    setImages(list)
  }, [projectId])

  useEffect(() => {
    reload().catch((err) => setError(err.message))
  }, [reload])

  useEffect(() => {
    api.detectors().then(setDetectors, () => {})
  }, [])

  // Runs an action with the buttons disabled and puts any failure on screen.
  async function run(action: () => Promise<void>) {
    setBusy(true)
    setError('')
    try {
      await action()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const update = (body: { assist?: boolean; detector?: string }) =>
    run(async () => setProject(await api.updateProject(projectId, body)))

  const upload = (files: File[]) =>
    run(async () => {
      if (!files.length) return
      setNote(`Uploading ${files.length} files…`)
      const { added, rejected } = await api.upload(projectId, files)
      setNote(
        `Added ${added.length} images.` +
          (rejected.length ? ` Not images, skipped: ${rejected.join(', ')}` : ''),
      )
      await reload()
    })

  function onDrop(e: DragEvent) {
    e.preventDefault()
    setDragOver(false)
    upload([...e.dataTransfer.files])
  }

  const addLabel = (e: FormEvent) => {
    e.preventDefault()
    run(async () => {
      await api.addLabel(projectId, newLabel)
      setNewLabel('')
      await reload()
    })
  }

  const removeLabel = (label: Label) => {
    if (!confirm(`Delete label "${label.name}"? Annotations using it are deleted too.`)) return
    run(async () => {
      await api.deleteLabel(label.id)
      await reload()
    })
  }

  const removeImage = (image: ImageInfo) => {
    if (!confirm(`Delete ${image.filename} and its annotations?`)) return
    run(async () => {
      await api.deleteImage(image.id)
      await reload()
    })
  }

  // Pre-label everything not yet marked done. One request per image so the
  // counter moves and a failure only loses the image it happened on.
  const prelabelAll = () =>
    run(async () => {
      const todo = images.filter((image) => !image.done)
      const skipped: Record<string, number> = {}
      let boxes = 0
      for (const [i, image] of todo.entries()) {
        setNote(`Pre-labelling ${i + 1} of ${todo.length}…`)
        const out = await api.detect(image.id, DEFAULT_CONF)
        boxes += out.annotations.length
        for (const [name, n] of Object.entries(out.skipped)) skipped[name] = (skipped[name] ?? 0) + n
      }
      const missed = Object.entries(skipped)
        .sort((a, b) => b[1] - a[1])
        .map(([name, n]) => `${name} (${n})`)
      setNote(
        `Added ${boxes} boxes on ${todo.length} images.` +
          (missed.length ? ` Detected but no matching label: ${missed.join(', ')}.` : ''),
      )
      await reload()
    })

  if (!project) return <main className="page">{error ? <p className="error">{error}</p> : null}</main>

  const firstTodo = images.find((image) => !image.done) ?? images[0]
  const exportable = onlyDone ? project.done_count > 0 : images.length > 0

  return (
    <main className="page">
      <a href="#/">← Projects</a>
      <h1>{project.name}</h1>
      <div className="row">
        <span className="muted grow">
          {project.done_count} of {project.image_count} images done
        </span>
        {project.assist && detectors.length > 1 && (
          <label className="row" title="Model used for pre-labelling. Other YOLO weights placed in backend/weights show up here.">
            Detector
            <select
              value={project.detector}
              disabled={busy}
              onChange={(e) => update({ detector: e.target.value })}
            >
              {detectors.map((name) => (
                <option key={name} value={name}>
                  {detectorName(name)}
                </option>
              ))}
            </select>
          </label>
        )}
        <label className="row" title="Switch off to label by hand only, as the baseline for measuring effort">
          <input
            type="checkbox"
            checked={project.assist}
            disabled={busy}
            onChange={(e) => update({ assist: e.target.checked })}
          />
          AI assistance
        </label>
      </div>

      <section className="card">
        <h2>Labels</h2>
        <div className="row wrap">
          {project.labels.map((label) => (
            <span
              key={label.id}
              className="chip"
              style={{ background: label.color, color: textOn(label.color) }}
            >
              {label.name}
              <button title="Delete label" onClick={() => removeLabel(label)}>
                ×
              </button>
            </span>
          ))}
          <form className="row" onSubmit={addLabel}>
            <input
              required
              placeholder="New label"
              value={newLabel}
              onChange={(e) => setNewLabel(e.target.value)}
            />
            <button disabled={busy}>Add</button>
          </form>
        </div>
      </section>

      <section className="card">
        <h2>Images</h2>
        <div className="row wrap">
          <label className="button">
            Upload images
            <input
              hidden
              type="file"
              accept="image/*"
              multiple
              onChange={(e) => {
                upload([...(e.target.files ?? [])])
                e.target.value = ''
              }}
            />
          </label>
          {project.assist && (
            <button disabled={busy || !images.length} onClick={prelabelAll}>
              Pre-label all with AI
            </button>
          )}
          {firstTodo && (
            <a className="button primary" href={`#/p/${projectId}/i/${firstTodo.id}`}>
              Start annotating
            </a>
          )}
        </div>
        {note && <p className="muted">{note}</p>}
        {error && <p className="error">{error}</p>}

        <div
          className={`grid ${dragOver ? 'drag-over' : ''}`}
          onDragOver={(e) => {
            e.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
        >
          {images.length === 0 && <p className="muted">Drop images here, or use the upload button.</p>}
          {images.map((image) => (
            <figure key={image.id} className={image.done ? 'done' : ''}>
              <a href={`#/p/${projectId}/i/${image.id}`}>
                <img loading="lazy" src={api.thumbUrl(image.id)} alt={image.filename} />
              </a>
              <figcaption>
                <span title={image.filename}>{image.filename}</span>
                <span className="muted">
                  {image.annotation_count} obj{image.done ? ' · done' : ''}
                </span>
              </figcaption>
              <button className="remove" title="Delete image" onClick={() => removeImage(image)}>
                ×
              </button>
            </figure>
          ))}
        </div>
      </section>

      <section className="card">
        <h2>Export</h2>
        <div className="row wrap">
          <select value={format} onChange={(e) => setFormat(e.target.value as ExportFormat)}>
            <option value="coco">COCO JSON</option>
            <option value="yolo">YOLO (boxes)</option>
            <option value="yolo-seg">YOLO (polygons)</option>
          </select>
          <label className="row">
            <input type="checkbox" checked={onlyDone} onChange={(e) => setOnlyDone(e.target.checked)} />
            only images marked done
          </label>
          {exportable ? (
            <a className="button" href={api.exportUrl(projectId, format, onlyDone)}>
              Download zip
            </a>
          ) : (
            <button disabled>Download zip</button>
          )}
        </div>
        <p className="muted">
          {exportable
            ? 'The zip holds the annotation files together with the images.'
            : onlyDone
              ? 'No image is marked done yet. Mark images done in the editor, or untick the box to export everything.'
              : 'Upload images first.'}
        </p>
      </section>
    </main>
  )
}

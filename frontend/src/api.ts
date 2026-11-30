export type Point = [number, number]

export type Label = { id: number; name: string; color: string }

export type Project = {
  id: number
  name: string
  created_at: string
  detector: string
  assist: boolean // false = AI tools off, used for the manual baseline
  labels: Label[]
  image_count: number
  done_count: number
}

export type ImageInfo = {
  id: number
  filename: string
  width: number
  height: number
  done: boolean
  annotation_count: number
}

export type Annotation = {
  id: number
  image_id: number
  label_id: number
  kind: 'box' | 'polygon'
  points: Point[]
  source: 'manual' | 'detector' | 'sam'
  score: number | null
  edited: boolean
}

export type NewAnnotation = Pick<Annotation, 'label_id' | 'kind' | 'points'> &
  Partial<Pick<Annotation, 'source' | 'score' | 'edited'>> & {
    // set when undo puts a deleted AI suggestion back, so it stops counting as rejected
    undo_reject?: boolean
  }

export type ExportFormat = 'coco' | 'yolo' | 'yolo-seg'

// Open-vocabulary detectors (YOLOE) look for whatever the project's labels name.
export const isOpenVocab = (detector: string) => detector.startsWith('yoloe')

// Starting threshold for pre-labels, a compromise (eval/results/domains.json):
// on everyday classes a higher one means fewer wrong boxes to delete, while on
// unusual classes YOLOE scores so low that a higher one shows nothing at all.
// The user moves it per image.
export const DEFAULT_CONF = 0.25

export function detectorName(file: string) {
  if (isOpenVocab(file)) return `${file}: finds any label by name`
  if (file === 'yolo11n.pt') return `${file}: 80 everyday COCO classes`
  return `${file}: trained classes only`
}

export type Effort = {
  images: number
  objects: number
  seconds: number
  actions: number
  seconds_per_image: number | null
  seconds_per_object: number | null
  actions_per_object: number | null
}

export type Outcome = { kept: number; edited: number; rejected: number }

export type ProjectStats = {
  project: { id: number; name: string; assist: boolean }
  images: number
  done: number
  manual_objects: number
  mixed_modes: boolean // AI switch was changed part-way; left out of the comparison
  effort: Effort
  suggestions: { detector: Outcome; sam: Outcome }
}

export type Stats = {
  projects: ProjectStats[]
  comparison: {
    manual: Effort
    assisted: Effort
    saved_percent: Record<'seconds_per_image' | 'seconds_per_object' | 'actions_per_object', number | null>
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch('/api' + path, init)
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`
    try {
      // FastAPI sends {detail: "text"} for our own errors and
      // {detail: [{msg: ...}]} for validation errors
      const { detail } = await res.json()
      message = typeof detail === 'string' ? detail : (detail?.[0]?.msg ?? message)
    } catch {
      // body wasn't JSON, keep the status line
    }
    throw new Error(message)
  }
  return res.status === 204 ? (undefined as T) : res.json()
}

function send(method: string, body?: unknown): RequestInit {
  if (body === undefined) return { method }
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

export const api = {
  projects: () => request<Project[]>('/projects'),
  project: (id: number) => request<Project>(`/projects/${id}`),
  createProject: (name: string, labels: string[], assist: boolean) =>
    request<Project>('/projects', send('POST', { name, labels, assist })),
  updateProject: (id: number, body: { assist?: boolean; detector?: string }) =>
    request<Project>(`/projects/${id}`, send('PATCH', body)),
  detectors: () => request<string[]>('/detectors'),
  deleteProject: (id: number) => request<void>(`/projects/${id}`, send('DELETE')),

  addLabel: (projectId: number, name: string) =>
    request<Label>(`/projects/${projectId}/labels`, send('POST', { name })),
  deleteLabel: (id: number) => request<void>(`/labels/${id}`, send('DELETE')),

  images: (projectId: number) => request<ImageInfo[]>(`/projects/${projectId}/images`),
  upload: (projectId: number, files: File[]) => {
    const form = new FormData()
    for (const file of files) form.append('files', file)
    return request<{ added: ImageInfo[]; rejected: string[] }>(`/projects/${projectId}/images`, {
      method: 'POST',
      body: form,
    })
  },
  setDone: (imageId: number, done: boolean) =>
    request<ImageInfo>(`/images/${imageId}`, send('PATCH', { done })),
  deleteImage: (id: number) => request<void>(`/images/${id}`, send('DELETE')),

  annotations: (imageId: number) => request<Annotation[]>(`/images/${imageId}/annotations`),
  createAnnotation: (imageId: number, body: NewAnnotation) =>
    request<Annotation>(`/images/${imageId}/annotations`, send('POST', body)),
  updateAnnotation: (id: number, body: { points?: Point[]; label_id?: number; edited?: boolean }) =>
    request<Annotation>(`/annotations/${id}`, send('PATCH', body)),
  deleteAnnotation: (id: number) => request<void>(`/annotations/${id}`, send('DELETE')),

  detect: (imageId: number, conf: number) =>
    request<{ annotations: Annotation[]; skipped: Record<string, number> }>(
      `/images/${imageId}/detect`,
      send('POST', { conf }),
    ),
  prepare: (imageId: number) => request<void>(`/images/${imageId}/prepare`, send('POST')),
  // box is [x1, y1, x2, y2]; either a box or a positive point is needed
  segment: (imageId: number, points: Point[], labels: number[], box: number[] | null) =>
    request<{ points: Point[]; score: number }>(
      `/images/${imageId}/segment`,
      send('POST', { points, labels, box }),
    ),

  stats: () => request<Stats>('/stats'),
  // keepalive lets the request finish even if the page is being closed
  logSession: (imageId: number, body: { active_ms: number; clicks: number; keys: number }) =>
    request<void>(`/images/${imageId}/sessions`, { ...send('POST', body), keepalive: true }),

  fileUrl: (imageId: number) => `/api/images/${imageId}/file`,
  thumbUrl: (imageId: number) => `/api/images/${imageId}/thumb`,
  exportUrl: (projectId: number, format: ExportFormat, onlyDone: boolean) =>
    `/api/projects/${projectId}/export?format=${format}&only_done=${onlyDone}`,
}

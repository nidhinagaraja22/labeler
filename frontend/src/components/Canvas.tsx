import type Konva from 'konva'
import { Fragment, useEffect, useRef, useState } from 'react'
import {
  Circle,
  Group,
  Image as KonvaImage,
  Label as KonvaLabel,
  Layer,
  Line,
  Rect,
  Stage,
  Tag,
  Text,
  Transformer,
} from 'react-konva'
import type { Annotation, Label, Point } from '../api'
import { textOn } from '../color'

export type Tool = 'select' | 'box' | 'polygon' | 'segment'

type MouseEvt = Konva.KonvaEventObject<MouseEvent>

type Props = {
  bitmap: HTMLImageElement
  annotations: Annotation[]
  labels: Label[]
  tool: Tool
  color: string // colour of the label that new shapes will get
  selectedId: number | null
  seg: { points: Point[]; labels: number[]; box: [Point, Point] | null; polygon: Point[] | null }
  // bumped by the parent after every save attempt; shapes are keyed on it so a
  // rejected edit snaps back to what the server has
  rev: number
  onSelect(id: number | null): void
  onCreate(kind: 'box' | 'polygon', points: Point[]): void
  onChange(id: number, points: Point[]): void
  onSegClick(point: Point, positive: boolean): void
  onSegBox(box: [Point, Point]): void
}

// All shapes live in image pixel coordinates. The stage is scaled and moved
// to zoom and pan, so nothing has to be converted when saving.
export default function Canvas(props: Props) {
  const { bitmap, tool, annotations, selectedId, seg } = props
  const width = bitmap.naturalWidth
  const height = bitmap.naturalHeight

  const wrapRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<Konva.Stage>(null)
  const transformerRef = useRef<Konva.Transformer>(null)
  const boxNodes = useRef(new Map<number, Konva.Rect>())

  const [size, setSize] = useState({ w: 0, h: 0 })
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })
  const [boxDraft, setBoxDraft] = useState<[Point, Point] | null>(null)
  const [polyDraft, setPolyDraft] = useState<Point[]>([])
  const [cursor, setCursor] = useState<Point | null>(null)
  const [spaceDown, setSpaceDown] = useState(false)
  // A drag with the segment tool ends in a mouseup and then a click. The drag
  // has already been used as a box, so that click must not also add a point.
  const skipClick = useRef(false)

  useEffect(() => {
    const el = wrapRef.current!
    const observer = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  // true once the user has zoomed or panned this image themselves
  const moved = useRef(false)

  function fit() {
    const scale = Math.min(size.w / width, size.h / height) * 0.94
    setView({ scale, x: (size.w - width * scale) / 2, y: (size.h - height * scale) / 2 })
    moved.current = false
  }

  const ready = size.w > 0
  useEffect(() => {
    moved.current = false
  }, [bitmap])

  // Fit a new image, and keep it fitted while the window is resized, but
  // leave the view alone once the user has chosen their own zoom.
  useEffect(() => {
    if (ready && !moved.current) fit()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bitmap, size.w, size.h])

  useEffect(() => {
    setBoxDraft(null)
    setPolyDraft([])
  }, [tool, bitmap])

  // resize handles go on the selected box, if there is one
  useEffect(() => {
    const node = tool === 'select' && selectedId != null ? boxNodes.current.get(selectedId) : null
    transformerRef.current?.nodes(node ? [node] : [])
  }, [tool, selectedId, annotations, props.rev])

  function finishPolygon() {
    if (polyDraft.length >= 3) props.onCreate('polygon', polyDraft)
    setPolyDraft([])
  }

  useEffect(() => {
    const typing = (e: KeyboardEvent) =>
      ['INPUT', 'SELECT', 'TEXTAREA'].includes((e.target as HTMLElement).tagName)
    const down = (e: KeyboardEvent) => {
      if (typing(e)) return
      if (e.code === 'Space') {
        e.preventDefault()
        setSpaceDown(true)
      } else if (e.key === 'Enter' && tool === 'polygon') {
        finishPolygon()
      } else if (e.key === 'Escape') {
        setBoxDraft(null)
        setPolyDraft([])
      }
    }
    const up = (e: KeyboardEvent) => e.code === 'Space' && setSpaceDown(false)
    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    return () => {
      window.removeEventListener('keydown', down)
      window.removeEventListener('keyup', up)
    }
  })

  function pointer(): Point {
    const pos = stageRef.current!.getRelativePointerPosition()!
    return [pos.x, pos.y]
  }
  const inside = ([x, y]: Point) => x >= 0 && y >= 0 && x <= width && y <= height
  const clamp = ([x, y]: Point): Point => [
    Math.min(Math.max(x, 0), width),
    Math.min(Math.max(y, 0), height),
  ]

  function onMouseDown(e: MouseEvt) {
    if (e.evt.button !== 0 || spaceDown) return
    skipClick.current = false
    // with the segment tool a drag draws a rough box around the object
    if (tool === 'box' || tool === 'segment') {
      const start = clamp(pointer())
      setBoxDraft([start, start])
    } else if (tool === 'select') {
      const onBackground = e.target === e.target.getStage() || e.target.name() === 'backdrop'
      if (onBackground) props.onSelect(null)
    }
  }

  function onMouseMove() {
    const at = clamp(pointer())
    if (boxDraft) setBoxDraft([boxDraft[0], at])
    if (tool === 'polygon') setCursor(at)
  }

  function finishBox() {
    if (!boxDraft) return
    const [[x1, y1], [x2, y2]] = boxDraft
    // ignore accidental clicks: the box must be a few screen pixels in each direction
    if (Math.abs(x2 - x1) * view.scale > 4 && Math.abs(y2 - y1) * view.scale > 4) {
      if (tool === 'segment') {
        props.onSegBox(boxDraft)
        skipClick.current = true
      } else {
        props.onCreate('box', boxDraft)
      }
    }
    setBoxDraft(null)
  }

  function onClick(e: MouseEvt) {
    if (e.evt.button !== 0 || spaceDown) return
    if (skipClick.current) {
      skipClick.current = false
      return
    }
    const at = pointer()
    if (tool === 'segment') {
      if (inside(at)) props.onSegClick(at, !e.evt.altKey)
    } else if (tool === 'polygon') {
      const first = polyDraft[0]
      const closing =
        polyDraft.length >= 3 && Math.hypot(at[0] - first[0], at[1] - first[1]) * view.scale < 10
      if (closing) finishPolygon()
      else setPolyDraft([...polyDraft, clamp(at)])
    }
  }

  function onContextMenu(e: MouseEvt) {
    e.evt.preventDefault()
    if (tool !== 'segment') return
    const at = pointer()
    if (inside(at)) props.onSegClick(at, false)
  }

  // zoom around the pointer: the image point under it stays under it
  function onWheel(e: Konva.KonvaEventObject<WheelEvent>) {
    e.evt.preventDefault()
    const at = stageRef.current!.getPointerPosition()!
    // trackpad pinch arrives as ctrl+wheel with much smaller deltas
    const factor = Math.exp(-e.evt.deltaY * (e.evt.ctrlKey ? 0.01 : 0.0015))
    const scale = Math.min(Math.max(view.scale * factor, 0.05), 40)
    const imageX = (at.x - view.x) / view.scale
    const imageY = (at.y - view.y) / view.scale
    setView({ scale, x: at.x - imageX * scale, y: at.y - imageY * scale })
    moved.current = true
  }

  const byId = new Map(props.labels.map((label) => [label.id, label]))
  const editable = tool === 'select' && !spaceDown
  const flat = (points: Point[]) => points.flat()

  return (
    <div ref={wrapRef} className={`canvas tool-${spaceDown ? 'pan' : tool}`}>
      {ready && (
        <Stage
          ref={stageRef}
          width={size.w}
          height={size.h}
          x={view.x}
          y={view.y}
          scaleX={view.scale}
          scaleY={view.scale}
          draggable={spaceDown || tool === 'select'}
          onDragEnd={(e) => {
            // drags of shapes bubble up here too
            if (e.target !== stageRef.current) return
            setView({ ...view, x: e.target.x(), y: e.target.y() })
            moved.current = true
          }}
          onMouseDown={onMouseDown}
          onMouseMove={onMouseMove}
          onMouseUp={finishBox}
          onMouseLeave={finishBox}
          onClick={onClick}
          onContextMenu={onContextMenu}
          onWheel={onWheel}
        >
          <Layer>
            <KonvaImage image={bitmap} name="backdrop" />

            {annotations.map((ann) => {
              const label = byId.get(ann.label_id)
              const shared = {
                ann,
                color: label?.color ?? '#888888',
                name: label?.name ?? '?',
                selected: ann.id === selectedId,
                editable,
                scale: view.scale,
                onSelect: () => props.onSelect(ann.id),
                onChange: (points: Point[]) => props.onChange(ann.id, points),
              }
              const key = `${ann.id}-${props.rev}`
              return ann.kind === 'box' ? (
                <BoxShape
                  key={key}
                  {...shared}
                  nodeRef={(node) => {
                    if (node) boxNodes.current.set(ann.id, node)
                    else boxNodes.current.delete(ann.id)
                  }}
                />
              ) : (
                <PolygonShape key={key} {...shared} />
              )
            })}

            <Transformer
              ref={transformerRef}
              rotateEnabled={false}
              keepRatio={false}
              flipEnabled={false}
              ignoreStroke
              anchorSize={9}
              borderEnabled={false}
            />

            {boxDraft && (
              <Rect
                x={Math.min(boxDraft[0][0], boxDraft[1][0])}
                y={Math.min(boxDraft[0][1], boxDraft[1][1])}
                width={Math.abs(boxDraft[1][0] - boxDraft[0][0])}
                height={Math.abs(boxDraft[1][1] - boxDraft[0][1])}
                stroke={props.color}
                strokeWidth={2}
                strokeScaleEnabled={false}
                dash={[6, 4]}
                listening={false}
              />
            )}

            {polyDraft.length > 0 && (
              <>
                <Line
                  points={flat(cursor ? [...polyDraft, cursor] : polyDraft)}
                  stroke={props.color}
                  strokeWidth={2}
                  strokeScaleEnabled={false}
                  listening={false}
                />
                {polyDraft.map(([x, y], i) => (
                  <Circle
                    key={i}
                    x={x}
                    y={y}
                    // the first point is bigger: clicking it closes the shape
                    radius={(i === 0 ? 6 : 3.5) / view.scale}
                    fill={i === 0 ? '#fff' : props.color}
                    stroke={props.color}
                    strokeWidth={2}
                    strokeScaleEnabled={false}
                    listening={false}
                  />
                ))}
              </>
            )}

            {seg.box && (
              <Rect
                x={Math.min(seg.box[0][0], seg.box[1][0])}
                y={Math.min(seg.box[0][1], seg.box[1][1])}
                width={Math.abs(seg.box[1][0] - seg.box[0][0])}
                height={Math.abs(seg.box[1][1] - seg.box[0][1])}
                stroke="#ffffff"
                strokeWidth={1}
                strokeScaleEnabled={false}
                dash={[3, 3]}
                listening={false}
              />
            )}
            {seg.polygon && (
              <Line
                points={flat(seg.polygon)}
                closed
                stroke={props.color}
                strokeWidth={2}
                strokeScaleEnabled={false}
                dash={[6, 4]}
                fill={props.color + '55'}
                listening={false}
              />
            )}
            {seg.points.map(([x, y], i) => (
              <Circle
                key={i}
                x={x}
                y={y}
                radius={5 / view.scale}
                fill={seg.labels[i] ? '#22c55e' : '#ef4444'}
                stroke="#fff"
                strokeWidth={2}
                strokeScaleEnabled={false}
                listening={false}
              />
            ))}
          </Layer>
        </Stage>
      )}

      <div className="zoom">
        <span>{Math.round(view.scale * 100)}%</span>
        <button onClick={fit}>Fit</button>
      </div>
    </div>
  )
}

type ShapeProps = {
  ann: Annotation
  color: string
  name: string
  selected: boolean
  editable: boolean
  scale: number
  onSelect(): void
  onChange(points: Point[]): void
}

function NameTag({ at, text, color, scale }: { at: Point; text: string; color: string; scale: number }) {
  // counter-scaled so the text stays the same size on screen at any zoom
  return (
    <KonvaLabel x={at[0]} y={at[1]} scaleX={1 / scale} scaleY={1 / scale} offsetY={19} listening={false}>
      <Tag fill={color} />
      <Text text={text} fontSize={12} padding={3} fill={textOn(color)} />
    </KonvaLabel>
  )
}

function BoxShape(props: ShapeProps & { nodeRef: (node: Konva.Rect | null) => void }) {
  const { ann, color, selected, editable } = props
  const [[x1, y1], [x2, y2]] = ann.points

  return (
    <>
      <Rect
        ref={props.nodeRef}
        x={x1}
        y={y1}
        width={x2 - x1}
        height={y2 - y1}
        stroke={color}
        strokeWidth={selected ? 3 : 2}
        strokeScaleEnabled={false}
        fill={color + (selected ? '40' : '1a')}
        listening={editable}
        draggable={editable}
        onMouseDown={props.onSelect}
        onDragEnd={(e) => {
          const node = e.target
          props.onChange([
            [node.x(), node.y()],
            [node.x() + node.width(), node.y() + node.height()],
          ])
        }}
        onTransformEnd={(e) => {
          // the transformer resizes by scaling the node; fold that back into width/height
          const node = e.target
          const w = node.width() * node.scaleX()
          const h = node.height() * node.scaleY()
          node.scale({ x: 1, y: 1 })
          props.onChange([
            [node.x(), node.y()],
            [node.x() + w, node.y() + h],
          ])
        }}
      />
      <NameTag at={[x1, y1]} text={props.name} color={color} scale={props.scale} />
    </>
  )
}

function PolygonShape(props: ShapeProps) {
  const { ann, color, selected, editable, scale } = props
  // a handle being dragged: an existing vertex, or a midpoint that becomes a new one
  const [drag, setDrag] = useState<{ index: number; insert: boolean; at: Point } | null>(null)

  function apply(d: NonNullable<typeof drag>): Point[] {
    const points = [...ann.points]
    if (d.insert) points.splice(d.index + 1, 0, d.at)
    else points[d.index] = d.at
    return points
  }

  const live = drag ? apply(drag) : ann.points
  const top = live.reduce((a, b) => (b[1] < a[1] ? b : a))

  const handle = (index: number, insert: boolean) => ({
    draggable: true,
    onDragMove: (e: Konva.KonvaEventObject<DragEvent>) =>
      setDrag({ index, insert, at: [e.target.x(), e.target.y()] }),
    onDragEnd: (e: Konva.KonvaEventObject<DragEvent>) => {
      props.onChange(apply({ index, insert, at: [e.target.x(), e.target.y()] }))
      setDrag(null)
    },
  })

  return (
    <Group
      listening={editable}
      draggable={editable}
      onMouseDown={props.onSelect}
      onDragEnd={(e) => {
        if (e.target !== e.currentTarget) return // a handle was dragged, not the whole shape
        const { x: dx, y: dy } = e.target.position()
        e.target.position({ x: 0, y: 0 })
        props.onChange(ann.points.map(([x, y]) => [x + dx, y + dy]))
      }}
    >
      <Line
        points={live.flat()}
        closed
        stroke={color}
        strokeWidth={selected ? 3 : 2}
        strokeScaleEnabled={false}
        fill={color + (selected ? '40' : '1a')}
      />
      <NameTag at={top} text={props.name} color={color} scale={scale} />

      {/* Handles are placed from the saved points, not the live ones, so the
          one under the mouse isn't re-created mid-drag. */}
      {selected &&
        editable &&
        ann.points.map((point, i) => {
          const next = ann.points[(i + 1) % ann.points.length]
          return (
            <Fragment key={i}>
              <Circle
                x={(point[0] + next[0]) / 2}
                y={(point[1] + next[1]) / 2}
                radius={4 / scale}
                fill={color}
                opacity={0.55}
                {...handle(i, true)}
              />
              <Circle
                x={point[0]}
                y={point[1]}
                radius={5.5 / scale}
                fill="#fff"
                stroke={color}
                strokeWidth={2}
                strokeScaleEnabled={false}
                {...handle(i, false)}
                onDblClick={() => {
                  if (ann.points.length > 3) props.onChange(ann.points.filter((_, j) => j !== i))
                }}
              />
            </Fragment>
          )
        })}
    </Group>
  )
}

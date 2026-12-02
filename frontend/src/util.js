// Risk helpers. The API response shape is detected automatically, so the UI keeps
// working if the backend's field names differ slightly.

export const norm = (v) => (typeof v === 'number' ? (v > 1 ? v / 100 : v) : 0)
export const pct = (v) => (typeof v === 'number' ? `${(norm(v) * 100).toFixed(1)}%` : '-')
export const riskColor = (v) => {
  const x = Math.max(0, Math.min(1, v))
  return `hsl(${Math.round(125 - 125 * x)} 62% 40%)`
}
export const short = (s, n = 26) => (s && s.length > n ? s.slice(0, n - 1) + '…' : s)

// Mission-level risk: first matching numeric field, searched in priority order.
export function findMissionRisk(res) {
  const patterns = [/^mission_risk$/i, /mission.*risk/i, /(overall|total).*risk/i, /^risk$/i]
  const skip = /interval|ci|std|var|low|high|p\d+/i
  for (const p of patterns) {
    let found = null
    const walk = (n) => {
      if (found !== null || !n || typeof n !== 'object') return
      for (const [k, v] of Object.entries(n)) {
        if (typeof v === 'number' && p.test(k) && !skip.test(k)) {
          found = v
          return
        }
      }
      for (const v of Object.values(n)) walk(v)
    }
    walk(res)
    if (found !== null) return found
  }
  return null
}

// Interval: a field whose name mentions interval/ci, as [lo, hi] or an object of numbers.
export function findInterval(res) {
  let out = null
  const walk = (n) => {
    if (out || !n || typeof n !== 'object') return
    for (const [k, v] of Object.entries(n)) {
      if (/interval|ci_?\d*$|confidence/i.test(k)) {
        let nums = []
        if (Array.isArray(v)) nums = v.filter((x) => typeof x === 'number')
        else if (v && typeof v === 'object') nums = Object.values(v).filter((x) => typeof x === 'number')
        if (nums.length >= 2) {
          out = [Math.min(...nums), Math.max(...nums)]
          return
        }
      }
    }
    for (const v of Object.values(n)) walk(v)
  }
  walk(res)
  return out
}

// Per-task risk: an object keyed by task id, or an array of objects with id/task_id.
export function extractTaskRisks(res, ids) {
  const idSet = new Set(ids)
  const need = Math.min(2, ids.length)
  const score = (o) => {
    if (typeof o === 'number') return o
    if (o && typeof o === 'object') {
      const pref = ['adjusted_risk', 'adjusted', 'final_risk', 'propagated_risk', 'risk', 'posterior', 'base_risk']
      for (const k of pref) if (typeof o[k] === 'number') return o[k]
      for (const [k, v] of Object.entries(o)) if (typeof v === 'number' && /risk/i.test(k)) return v
    }
    return null
  }
  const walk = (node) => {
    if (!node || typeof node !== 'object') return null
    if (Array.isArray(node)) {
      const out = {}
      for (const it of node) {
        if (it && typeof it === 'object') {
          const id = it.id ?? it.task_id ?? it.task
          if (idSet.has(id)) {
            const s = score(it)
            if (s !== null) out[id] = s
          }
        }
      }
      if (Object.keys(out).length >= need) return out
    } else {
      const hit = Object.keys(node).filter((k) => idSet.has(k))
      if (hit.length >= need) {
        const out = {}
        for (const k of hit) {
          const s = score(node[k])
          if (s !== null) out[k] = s
        }
        if (Object.keys(out).length) return out
      }
    }
    for (const v of Object.values(node)) {
      const r = walk(v)
      if (r) return r
    }
    return null
  }
  return walk(res)
}

// Flatten every numeric leaf into [path, value] rows (for generic tables and charts).
export function flattenNumbers(obj, prefix = '', depth = 0, out = []) {
  if (typeof obj === 'number') {
    out.push([prefix || 'value', obj])
  } else if (Array.isArray(obj)) {
    if (obj.length <= 20 && depth < 4) obj.forEach((v, i) => flattenNumbers(v, `${prefix}[${i}]`, depth + 1, out))
  } else if (obj && typeof obj === 'object' && depth < 4) {
    for (const [k, v] of Object.entries(obj)) flattenNumbers(v, prefix ? `${prefix}.${k}` : k, depth + 1, out)
  }
  return out
}

// Column position of each task = longest dependency chain leading to it.
export function layout(mission) {
  const ids = mission.tasks.map((t) => t.id)
  const preds = {}
  ids.forEach((i) => (preds[i] = []))
  mission.relations.forEach((r) =>
    (r.sources || []).forEach((s) => {
      if (preds[r.target]) preds[r.target].push(s)
    })
  )
  const depth = {}
  const get = (id, stack = new Set()) => {
    if (depth[id] !== undefined) return depth[id]
    if (stack.has(id) || !preds[id]) return 0
    stack.add(id)
    const d = preds[id].length ? 1 + Math.max(...preds[id].map((p) => get(p, stack))) : 0
    depth[id] = d
    return d
  }
  ids.forEach((i) => get(i))
  const cols = {}
  ids.forEach((i) => {
    const d = depth[i] ?? 0
    if (!cols[d]) cols[d] = []
    cols[d].push(i)
  })
  const pos = {}
  Object.entries(cols).forEach(([d, list]) =>
    list.forEach((id, idx) => {
      pos[id] = { x: Number(d) * 270, y: idx * 80 }
    })
  )
  return pos
}

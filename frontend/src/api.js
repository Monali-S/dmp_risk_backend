export const BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

async function req(path, opts = {}) {
  const r = await fetch(BASE + path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  })
  const text = await r.text()
  let data
  try {
    data = JSON.parse(text)
  } catch {
    data = text
  }
  if (!r.ok) {
    throw new Error(`${r.status}: ${typeof data === 'string' ? data : JSON.stringify(data)}`)
  }
  return data
}

export const api = {
  health: () => req('/health'),
  summary: () => req('/missions/summary'),
  mission: (id) => req(`/missions/${id}`),
  predict: (id, unc = true) => req(`/missions/${id}/predict?uncertainty=${unc}`, { method: 'POST' }),
  whatif: (id, mitigations) =>
    req(`/missions/${id}/whatif`, { method: 'POST', body: JSON.stringify({ mitigations }) }),
  compare: (id, nSim) => req(`/missions/${id}/compare?n_sim=${nSim}`, { method: 'POST' }),
  benchmark: (body) => req('/benchmark', { method: 'POST', body: JSON.stringify(body) }),
  benchmarkReal: (p) =>
    req(`/benchmark/real?n_missions=${p.n_missions}&n_sim=${p.n_sim}&seed=${p.seed}`, { method: 'POST' }),
}

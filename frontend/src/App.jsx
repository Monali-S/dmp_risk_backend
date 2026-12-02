import { useEffect, useMemo, useState } from 'react'
import ReactFlow, { Background, Controls, MarkerType } from 'reactflow'
import 'reactflow/dist/style.css'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import { api, BASE } from './api'
import {
  norm, pct, riskColor, short, findMissionRisk, findInterval,
  extractTaskRisks, flattenNumbers, layout, findRiskByPath, AFTER, BEFORE,
} from './util'

const FACTORS = ['threat', 'resource_gap', 'uncertainty', 'complexity', 'criticality']

function Raw({ data }) {
  if (data === null || data === undefined) return null
  return (
    <details className="raw">
      <summary>Raw API response</summary>
      <pre>{JSON.stringify(data, null, 2)}</pre>
    </details>
  )
}

function Kpi({ label, value, sub, color }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={color ? { color } : undefined}>{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  )
}

function Graph({ mission, risks, selected, onSelect }) {
  const { nodes, edges } = useMemo(() => {
    const pos = layout(mission)
    const nodes = mission.tasks.map((t) => {
      const r = risks?.[t.id] ?? t.threat
      return {
        id: t.id,
        position: pos[t.id] || { x: 0, y: 0 },
        data: {
          label: (
            <div className="node">
              <b>{t.id}</b>
              <span>{short(t.name)}</span>
              <em>{pct(r)}</em>
            </div>
          ),
        },
        style: {
          background: riskColor(norm(r)),
          color: '#fff',
          border: selected === t.id ? '3px solid #0f172a' : '1px solid rgba(0,0,0,.25)',
          borderRadius: 10,
          width: 200,
          fontSize: 12,
          padding: 6,
        },
      }
    })
    const edges = []
    mission.relations.forEach((r, i) =>
      (r.sources || []).forEach((s) => {
        const syn = r.type === 'synergistic'
        const color = syn ? '#7c3aed' : '#64748b'
        edges.push({
          id: `${i}-${s}-${r.target}`,
          source: s,
          target: r.target,
          animated: syn,
          style: { stroke: color, strokeDasharray: syn ? '6 4' : undefined, strokeWidth: 1.6 },
          markerEnd: { type: MarkerType.ArrowClosed, color },
        })
      })
    )
    return { nodes, edges }
  }, [mission, risks, selected])

  return (
    <div className="graph">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        fitView
        minZoom={0.1}
        onNodeClick={(_, n) => onSelect(n.id)}
        proOptions={{ hideAttribution: true }}
      >
        <Background />
        <Controls />
      </ReactFlow>
      <div className="legend">
        <span>low risk</span>
        <i style={{ background: 'linear-gradient(90deg,hsl(125 62% 40%),hsl(60 62% 40%),hsl(0 62% 40%))' }} />
        <span>high risk</span>
        <span className="sep">|</span>
        <span>── hierarchical</span>
        <span style={{ color: '#7c3aed' }}>- - synergistic</span>
      </div>
    </div>
  )
}

function TaskPanel({ mission, taskId, risk }) {
  const t = mission.tasks.find((x) => x.id === taskId)
  if (!t) return <div className="panel muted">Click a task in the graph to see its details.</div>
  const incoming = mission.relations.filter((r) => r.target === t.id)
  const outgoing = mission.relations.filter((r) => (r.sources || []).includes(t.id))
  return (
    <div className="panel">
      <h3>{t.id} · {t.name}</h3>
      {risk !== undefined && (
        <div className="big" style={{ color: riskColor(norm(risk)) }}>Predicted risk {pct(risk)}</div>
      )}
      {FACTORS.map((f) => (
        <div className="bar-row" key={f}>
          <span>{f.replace('_', ' ')}</span>
          <div className="bar"><div style={{ width: `${norm(t[f]) * 100}%`, background: riskColor(norm(t[f])) }} /></div>
          <b>{t[f]}</b>
        </div>
      ))}
      <div className="rels">
        <div><b>Depends on:</b> {incoming.length ? incoming.map((r) => `${(r.sources || []).join(' + ')} (${r.type})`).join('; ') : 'none (starting task)'}</div>
        <div><b>Feeds into:</b> {outgoing.length ? outgoing.map((r) => `${r.target} (${r.type})`).join('; ') : 'none (final task)'}</div>
      </div>
    </div>
  )
}

function TasksTable({ mission, risks, onSelect }) {
  const rows = [...mission.tasks].sort((a, b) => (risks?.[b.id] ?? b.threat) - (risks?.[a.id] ?? a.threat))
  const chart = rows.slice(0, 10).map((t) => ({ name: t.id, risk: +(norm(risks?.[t.id] ?? t.threat) * 100).toFixed(1) }))
  return (
    <div>
      <h3>Top 10 riskiest tasks</h3>
      <div style={{ height: 220 }}>
        <ResponsiveContainer>
          <BarChart data={chart}>
            <XAxis dataKey="name" />
            <YAxis unit="%" />
            <Tooltip />
            <Bar dataKey="risk">
              {chart.map((c, i) => <Cell key={i} fill={riskColor(c.risk / 100)} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>ID</th><th>Name</th>{FACTORS.map((f) => <th key={f}>{f.replace('_', ' ')}</th>)}<th>Risk</th></tr>
          </thead>
          <tbody>
            {rows.map((t) => (
              <tr key={t.id} onClick={() => onSelect(t.id)}>
                <td>{t.id}</td><td>{t.name}</td>
                {FACTORS.map((f) => <td key={f}>{t[f]}</td>)}
                <td><b style={{ color: riskColor(norm(risks?.[t.id] ?? t.threat)) }}>{pct(risks?.[t.id])}</b></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function NumberView({ data }) {
  const rows = useMemo(() => flattenNumbers(data), [data])
  if (!rows.length) return <div className="muted">No numeric results in the response.</div>
  const chart = rows.slice(0, 24).map(([k, v]) => ({ name: short(k, 22), value: +v.toFixed(4) }))
  return (
    <div>
      <div style={{ height: 260 }}>
        <ResponsiveContainer>
          <BarChart data={chart} margin={{ bottom: 60 }}>
            <XAxis dataKey="name" angle={-35} textAnchor="end" interval={0} height={70} tick={{ fontSize: 10 }} />
            <YAxis />
            <Tooltip />
            <Bar dataKey="value" fill="#2563eb" />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="table-wrap" style={{ maxHeight: 260 }}>
        <table>
          <thead><tr><th>Metric</th><th>Value</th></tr></thead>
          <tbody>{rows.map(([k, v]) => <tr key={k}><td>{k}</td><td>{+v.toFixed(5)}</td></tr>)}</tbody>
        </table>
      </div>
    </div>
  )
}

function WhatIf({ mission, baseRisk, baseTask }) {
  const [list, setList] = useState({})
  const [tid, setTid] = useState(mission.tasks[0]?.id)
  const [val, setVal] = useState(0.3)
  const [res, setRes] = useState(null)
  const [err, setErr] = useState(null)
  const [busy, setBusy] = useState(false)
  const ids = mission.tasks.map((t) => t.id)

  useEffect(() => {
    setList({}); setRes(null); setErr(null); setTid(mission.tasks[0]?.id)
  }, [mission.id])

  const run = async () => {
    setBusy(true); setErr(null)
    try { setRes(await api.whatif(mission.id, list)) }
    catch (e) { setErr(e.message); setRes(null) }
    setBusy(false)
  }
  const after = res ? (findRiskByPath(res, AFTER) ?? findMissionRisk(res)) : null
  const before = res ? (findRiskByPath(res, BEFORE) ?? baseRisk) : baseRisk
  const afterTask = res ? extractTaskRisks(res, ids, 'after') : null
  const beforeTask = (res ? extractTaskRisks(res, ids, 'before', true) : null) ?? baseTask
  const deltas = afterTask && beforeTask
    ? Object.keys(afterTask).map((k) => ({ id: k, before: beforeTask[k], after: afterTask[k], d: norm(afterTask[k]) - norm(beforeTask[k] ?? 0) }))
        .sort((a, b) => a.d - b.d).slice(0, 12)
    : []
  const unchanged = after !== null && before !== null && Math.abs(norm(after) - norm(before)) < 1e-9

  return (
    <div>
      <p className="muted">Pick a task and a mitigation strength, add it, then run the what-if to see how mission risk changes.</p>
      <div className="row">
        <select value={tid} onChange={(e) => setTid(e.target.value)}>
          {mission.tasks.map((t) => <option key={t.id} value={t.id}>{t.id} · {short(t.name, 40)}</option>)}
        </select>
        <input type="range" min="0" max="1" step="0.05" value={val} onChange={(e) => setVal(+e.target.value)} />
        <b>{val.toFixed(2)}</b>
        <button onClick={() => setList({ ...list, [tid]: val })}>Add mitigation</button>
      </div>
      <div className="chips">
        {Object.entries(list).map(([k, v]) => (
          <span className="chip" key={k}>{k}: {v} <a onClick={() => { const c = { ...list }; delete c[k]; setList(c) }}>×</a></span>
        ))}
        {!Object.keys(list).length && <span className="muted">No mitigations added yet.</span>}
      </div>
      <button className="primary" disabled={busy || !Object.keys(list).length} onClick={run}>
        {busy ? 'Running…' : 'Run what-if'}
      </button>
      {err && <div className="error">Error: {err}<br />If this says 422, paste it to your developer or assistant: the mitigation format may differ.</div>}
      {res && (
        <div className="kpis">
          <Kpi label="Mission risk before" value={pct(before)} />
          <Kpi label="Mission risk after" value={pct(after)} color={after !== null && before !== null ? (norm(after) <= norm(before) ? '#15803d' : '#b91c1c') : undefined} />
          <Kpi label="Change" value={after !== null && before !== null ? `${((norm(after) - norm(before)) * 100).toFixed(1)} pts` : '-'} />
        </div>
      )}
      {res && unchanged && (
        <div className="error">
          The backend returned the same mission risk before and after. Check the raw response below. If it really is
          unchanged, try mitigating an earlier task that other tasks depend on, with a stronger value (for example 0.9).
        </div>
      )}
      {!!deltas.length && (
        <div className="table-wrap" style={{ maxHeight: 240 }}>
          <table>
            <thead><tr><th>Task</th><th>Before</th><th>After</th><th>Change</th></tr></thead>
            <tbody>{deltas.map((r) => <tr key={r.id}><td>{r.id}</td><td>{pct(r.before)}</td><td>{pct(r.after)}</td><td>{(r.d * 100).toFixed(1)} pts</td></tr>)}</tbody>
          </table>
        </div>
      )}
      <Raw data={res} />
    </div>
  )
}

function Compare({ mission }) {
  const [n, setN] = useState(20000)
  const [res, setRes] = useState(null)
  const [err, setErr] = useState(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => { setRes(null); setErr(null) }, [mission.id])
  const run = async () => {
    setBusy(true); setErr(null)
    try { setRes(await api.compare(mission.id, n)) } catch (e) { setErr(e.message) }
    setBusy(false)
  }
  return (
    <div>
      <p className="muted">Compares the correlation-based model against the baselines on this mission, using Monte Carlo simulation as ground truth.</p>
      <div className="row">
        <label>Simulations</label>
        <select value={n} onChange={(e) => setN(+e.target.value)}>
          {[5000, 20000, 50000, 100000].map((x) => <option key={x}>{x}</option>)}
        </select>
        <button className="primary" disabled={busy} onClick={run}>{busy ? 'Simulating…' : 'Run comparison'}</button>
      </div>
      {err && <div className="error">Error: {err}</div>}
      {res && <NumberView data={res} />}
      <Raw data={res} />
    </div>
  )
}

function Benchmark() {
  const [real, setReal] = useState(true)
  const [f, setF] = useState({ n_scenarios: 30, n_tasks: 12, n_sim: 5000, seed: 42 })
  const [r, setR] = useState({ n_missions: 20, n_sim: 5000, seed: 42 })
  const [res, setRes] = useState(null)
  const [err, setErr] = useState(null)
  const [busy, setBusy] = useState(false)
  const run = async () => {
    setBusy(true); setErr(null); setRes(null)
    try { setRes(real ? await api.benchmarkReal(r) : await api.benchmark(f)) } catch (e) { setErr(e.message) }
    setBusy(false)
  }
  const form = real ? r : f
  const setForm = real ? setR : setF
  return (
    <div>
      <div className="tabs">
        <button className={real ? 'on' : ''} onClick={() => { setReal(true); setRes(null) }}>Real-data missions</button>
        <button className={!real ? 'on' : ''} onClick={() => { setReal(false); setRes(null) }}>Generated scenarios</button>
      </div>
      <p className="muted">
        {real
          ? 'Runs the model against the baselines on randomly sampled missions from the real-data dataset (air-defence and recon tasks built from real strike events).'
          : 'Runs the model against the baselines over randomly generated scenarios.'}
      </p>
      <div className="row wrap">
        {Object.keys(form).map((k) => (
          <label key={k}>{k.replace('_', ' ')}
            <input type="number" value={form[k]} onChange={(e) => setForm({ ...form, [k]: +e.target.value })} />
          </label>
        ))}
        <button className="primary" disabled={busy} onClick={run}>{busy ? 'Running… (can take a while)' : 'Run benchmark'}</button>
      </div>
      {err && <div className="error">Error: {err}</div>}
      {res && real && <p className="muted">Averaged over {res.n_missions} missions, {res.n_sim} simulations each.</p>}
      {res && <NumberView data={real ? res.summary : res} />}
      <Raw data={res} />
    </div>
  )
}

export default function App() {
  const [apiOk, setApiOk] = useState(null)
  const [list, setList] = useState([])
  const [q, setQ] = useState('')
  const [selId, setSelId] = useState(null)
  const [mission, setMission] = useState(null)
  const [pred, setPred] = useState(null)
  const [err, setErr] = useState(null)
  const [tab, setTab] = useState('graph')
  const [selTask, setSelTask] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    // Free hosting sleeps when idle, so keep retrying for about 2 minutes.
    let cancelled = false
    const ping = async (n = 0) => {
      try {
        await api.health()
        if (cancelled) return
        setApiOk(true)
        api.summary().then(setList).catch((e) => setErr(e.message))
      } catch {
        if (cancelled) return
        if (n < 24) {
          setApiOk(null)
          setTimeout(() => ping(n + 1), 5000)
        } else {
          setApiOk(false)
        }
      }
    }
    ping()
    return () => { cancelled = true }
  }, [])

  useEffect(() => {
    if (!selId) return
    setLoading(true); setErr(null); setPred(null); setSelTask(null)
    Promise.all([api.mission(selId), api.predict(selId, true)])
      .then(([m, p]) => { setMission(m); setPred(p) })
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false))
  }, [selId])

  const ids = mission ? mission.tasks.map((t) => t.id) : []
  const risks = useMemo(() => (pred && mission ? extractTaskRisks(pred, ids) : null), [pred, mission])
  const mRisk = pred ? findMissionRisk(pred) : null
  const interval = pred ? findInterval(pred) : null
  const filtered = list.filter((m) => (m.name + m.id).toLowerCase().includes(q.toLowerCase())).slice(0, 150)
  const nSyn = mission ? mission.relations.filter((r) => r.type === 'synergistic').length : 0

  return (
    <div className="app">
      <header>
        <h1>Defence Mission Planning <span>Risk Dashboard</span></h1>
        <div className={`status ${apiOk === null ? '' : apiOk ? 'ok' : 'bad'}`}>
          {apiOk === null ? 'Connecting… (free hosting can take up to a minute to wake up)' : apiOk ? `API connected · ${BASE}` : `API not reachable · ${BASE}`}
        </div>
      </header>
      <div className="body">
        <aside>
          <input placeholder="Search missions…" value={q} onChange={(e) => setQ(e.target.value)} />
          <div className="count">{list.length} missions</div>
          <div className="list">
            {filtered.map((m) => (
              <div key={m.id} className={`item ${m.id === selId ? 'active' : ''}`} onClick={() => setSelId(m.id)}>
                <b>{m.id}</b>
                <span>{m.name}</span>
                <em>{m.task_count} tasks</em>
              </div>
            ))}
          </div>
        </aside>
        <main>
          {err && <div className="error">Error: {err}</div>}
          {!mission && !loading && <div className="empty">Select a mission on the left to analyse its risk.</div>}
          {loading && <div className="empty">Loading and predicting…</div>}
          {mission && !loading && (
            <>
              <h2>{mission.name}</h2>
              <p className="muted">{mission.description}</p>
              <div className="kpis">
                <Kpi label="Mission risk" value={pct(mRisk)} color={mRisk !== null ? riskColor(norm(mRisk)) : undefined} />
                <Kpi label="90% interval" value={interval ? `${pct(interval[0])} – ${pct(interval[1])}` : '-'} />
                <Kpi label="Tasks" value={mission.tasks.length} />
                <Kpi label="Relations" value={mission.relations.length} sub={`${nSyn} synergistic`} />
              </div>
              <div className="tabs">
                {[['graph', 'Task graph'], ['tasks', 'Tasks'], ['whatif', 'What-if'], ['compare', 'Compare methods'], ['bench', 'Benchmark']].map(([k, l]) => (
                  <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{l}</button>
                ))}
              </div>
              {tab === 'graph' && (
                <div className="split">
                  <Graph mission={mission} risks={risks} selected={selTask} onSelect={setSelTask} />
                  <TaskPanel mission={mission} taskId={selTask} risk={risks?.[selTask]} />
                </div>
              )}
              {tab === 'tasks' && <TasksTable mission={mission} risks={risks} onSelect={(id) => { setSelTask(id); setTab('graph') }} />}
              {tab === 'whatif' && <WhatIf mission={mission} baseRisk={mRisk} baseTask={risks} />}
              {tab === 'compare' && <Compare mission={mission} />}
              {tab === 'bench' && <Benchmark />}
              {tab !== 'bench' && <Raw data={pred} />}
            </>
          )}
        </main>
      </div>
    </div>
  )
}

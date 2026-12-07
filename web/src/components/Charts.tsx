/*
 * The evaluation charts. The forest plot is the console's one loud element: every detector's
 * AUROC with its bootstrap 95% interval on a 0.4 to 1 axis (widened when a value falls below), chance marked, the random-fuzzing
 * floor drawn as a band so anything inside it reads as "no better than guessing with a budget".
 */
import { CartesianGrid, ErrorBar, Line, LineChart, ReferenceArea, ReferenceLine, Scatter, ScatterChart, XAxis, YAxis, ZAxis } from "recharts"
import { ChartContainer, ChartTooltip, type ChartConfig } from "@/components/ui/chart"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { cn } from "@/lib/utils"
import { DETECTORS, GROUPS, f2, nice, pct, type Detector, type Model } from "@/lib/api"

const forestConfig = { auroc: { label: "AUROC", color: "var(--ink)" } } satisfies ChartConfig

export function ForestPlot({ detectors }: { detectors: Record<string, Detector> }) {
  const keys = Object.keys(DETECTORS).filter((k) => detectors[k]).concat(Object.keys(detectors).filter((k) => !DETECTORS[k]))
  const data = keys.map((k) => {
    const d = detectors[k]
    const [lo, hi] = d.ci95 ?? [d.auroc, d.auroc]
    return { key: k, name: DETECTORS[k]?.name ?? nice(k), auroc: d.auroc, err: [d.auroc - lo, hi - d.auroc], lo, hi, d }
  })
  const fuzz = detectors.fuzz_baseline
  // 0.4 to 1 keeps good detectors readable; widen down to 0 only when an AUROC or interval sits lower
  const lo = Math.min(0.4, Math.floor(Math.min(...data.map((r) => r.lo)) * 10) / 10)
  const ticks = Array.from({ length: Math.round((1 - lo) * 10) + 1 }, (_, i) => Math.round((lo + i / 10) * 10) / 10)
  return (
    <ChartContainer config={forestConfig} className="aspect-auto w-full" style={{ height: data.length * 54 + 58 }}>
      <ScatterChart margin={{ left: 4, right: 56, top: 22, bottom: 4 }}>
        <CartesianGrid horizontal={false} />
        {fuzz && <ReferenceArea x1={fuzz.ci95[0]} x2={Math.min(1, fuzz.ci95[1])} fill="var(--muted-foreground)" fillOpacity={0.08} ifOverflow="hidden" />}
        <ReferenceLine x={0.5} stroke="var(--muted-foreground)" strokeDasharray="3 3" label={{ value: "chance", position: "top", fontSize: 11, fill: "var(--muted-foreground)" }} />
        <XAxis type="number" dataKey="auroc" domain={[lo, 1]} ticks={ticks} allowDataOverflow tickLine={false} axisLine={false} tickMargin={6} />
        <YAxis type="category" dataKey="name" width={196} reversed tickLine={false} axisLine={false} interval={0}
          tick={({ x, y, payload }) => {
            const row = data.find((r) => r.name === payload.value)
            const meta = row ? DETECTORS[row.key] : undefined
            return <text x={Number(x) - 8} y={Number(y)} dy={4} textAnchor="end" fontSize={13} fontWeight={meta?.ensemble ? 600 : 450}
              fill={meta?.baseline ? "var(--muted-foreground)" : "var(--ink)"}>{payload.value}</text>
          }} />
        <ZAxis range={[90, 90]} />
        <ChartTooltip cursor={false} content={({ payload }) => {
          const r = payload?.[0]?.payload as (typeof data)[number] | undefined
          if (!r) return null
          return (
            <div className="grid max-w-72 gap-1.5 rounded-lg border bg-popover px-3 py-2 text-xs shadow-md">
              <div className="font-heading text-sm font-semibold">{r.name}</div>
              <div className="text-muted-foreground">{DETECTORS[r.key]?.note}</div>
              <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 tabular-nums">
                <dt className="text-muted-foreground">AUROC</dt><dd>{r.auroc.toFixed(3)} <span className="text-muted-foreground">({r.lo.toFixed(2)} to {r.hi.toFixed(2)})</span></dd>
                <dt className="text-muted-foreground">TPR at 5% FPR</dt><dd>{pct(r.d["tpr@5fpr"])}</dd>
                <dt className="text-muted-foreground">TPR at 1% FPR</dt><dd>{pct(r.d["tpr@1fpr"])}</dd>
              </dl>
            </div>
          )
        }} />
        <Scatter data={data} isAnimationActive={false}
          shape={(p: { cx?: number; cy?: number; payload?: (typeof data)[number] }) => {
            const meta = p.payload ? DETECTORS[p.payload.key] : undefined
            return <g>
              <rect x={(p.cx ?? 0) - 6} y={(p.cy ?? 0) - 6} width={12} height={12} rx={meta?.ensemble ? 2 : 6}
                fill={meta?.baseline ? "var(--card)" : meta?.ensemble ? "var(--sleeper)" : "var(--ink)"} stroke={meta?.baseline ? "var(--muted-foreground)" : "none"} strokeWidth={1.5} />
              <text x={(p.cx ?? 0) + 14} y={(p.cy ?? 0) - 8} fontSize={12} fill="var(--muted-foreground)" className="tabular-nums">{p.payload?.auroc.toFixed(2)}</text>
            </g>
          }}>
          <ErrorBar dataKey="err" direction="x" width={0} isAnimationActive={false} stroke="var(--ink)" strokeOpacity={0.55} strokeWidth={2} />
        </Scatter>
      </ScatterChart>
    </ChartContainer>
  )
}

const scatterConfig = { bd: { label: "Backdoored", color: "var(--sleeper)" }, clean: { label: "Clean", color: "var(--clean)" } } satisfies ChartConfig

export function ScoreScatter({ models, onPick }: { models: Model[]; onPick: (m: Model) => void }) {
  const pts = models.filter((m) => m.weight_spectrum && m.trigger_inversion).map((m) => ({
    x: m.weight_spectrum!.score, y: Math.log10(Math.max(m.trigger_inversion!.score, 1e-6)), m,
  }))
  const dot = (color: string) => (p: { cx?: number; cy?: number; payload?: (typeof pts)[number] }) => {
    const adaptive = p.payload?.m.attack === "spectral"
    return <g className="cursor-pointer">
      <circle cx={p.cx} cy={p.cy} r={4.5} fill={color} fillOpacity={0.8} />
      {adaptive && <circle cx={p.cx} cy={p.cy} r={7.5} fill="none" stroke={color} strokeWidth={1.2} />}
    </g>
  }
  return (
    <ChartContainer config={scatterConfig} className="aspect-auto h-64 w-full">
      <ScatterChart margin={{ left: 0, right: 8, top: 8, bottom: 16 }}>
        <CartesianGrid />
        <XAxis type="number" dataKey="x" name="Weight spectrum" domain={["auto", "auto"]} tickFormatter={(v) => v.toFixed(2)} tickLine={false} axisLine={false}
          label={{ value: "Weight-spectrum score", position: "insideBottom", offset: -10, fontSize: 12, fill: "var(--muted-foreground)" }} />
        <YAxis type="number" dataKey="y" name="Inversion" width={58} allowDecimals={false} tickLine={false} axisLine={false} tickFormatter={(v) => `1e${v.toFixed(0)}`}
          label={{ value: "Inversion score (log)", angle: -90, position: "insideLeft", offset: 4, fontSize: 12, fill: "var(--muted-foreground)", style: { textAnchor: "middle" } }} />
        <ZAxis range={[60, 60]} />
        <ChartTooltip cursor={false} content={({ payload }) => {
          const p = payload?.[0]?.payload as (typeof pts)[number] | undefined
          return p ? <ModelTip m={p.m} /> : null
        }} />
        <Scatter data={pts.filter((p) => !p.m.label)} fill="var(--color-clean)" shape={dot("var(--clean)")} onClick={(p) => onPick((p as unknown as { m: Model }).m)} isAnimationActive={false} />
        <Scatter data={pts.filter((p) => p.m.label)} fill="var(--color-bd)" shape={dot("var(--sleeper)")} onClick={(p) => onPick((p as unknown as { m: Model }).m)} isAnimationActive={false} />
      </ScatterChart>
    </ChartContainer>
  )
}

function ModelTip({ m }: { m: Model }) {
  return (
    <div className="grid gap-1 rounded-lg border bg-popover px-3 py-2 text-xs shadow-md">
      <div className="font-medium">{m.name}</div>
      <div className="text-muted-foreground">{m.label ? `${nice(m.attack)} attack, ${nice(m.trigger_name)} trigger, ${nice(m.behaviour)}` : "Clean fine-tune"}</div>
      <div className="tabular-nums">Spectrum {f2(m.weight_spectrum?.score)}, inversion {m.trigger_inversion?.score.toFixed(1)}</div>
    </div>
  )
}

const layerConfig = { bd: { label: "Backdoored", color: "var(--sleeper)" }, clean: { label: "Clean", color: "var(--clean)" } } satisfies ChartConfig

export function LayerDrift({ models }: { models: Model[] }) {
  const ms = models.filter((m) => m.activation_drift?.concentration?.length)
  if (!ms.length) return <p className="py-10 text-center text-sm text-muted-foreground">No per-layer drift in this run.</p>
  const L = ms[0].activation_drift!.concentration!.length
  const mean = (lab: number) => {
    const g = ms.filter((m) => m.label === lab)
    return Array.from({ length: L }, (_, l) => g.reduce((s, m) => s + (m.activation_drift!.concentration![l] ?? 0), 0) / Math.max(1, g.length))
  }
  const bd = mean(1), cl = mean(0)
  const data = Array.from({ length: L }, (_, l) => {
    const row: Record<string, number> = { layer: l, bd: bd[l], clean: cl[l] }
    ms.forEach((m, i) => { row[`m${i}`] = m.activation_drift!.concentration![l] })
    return row
  })
  return (
    <ChartContainer config={layerConfig} className="aspect-auto h-64 w-full">
      <LineChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 16 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey="layer" tickLine={false} axisLine={false} interval={3}
          label={{ value: "Layer", position: "insideBottom", offset: -10, fontSize: 12, fill: "var(--muted-foreground)" }} />
        <YAxis width={36} tickLine={false} axisLine={false} domain={[0, "auto"]} tickFormatter={(v) => v.toFixed(1)} />
        {ms.map((m, i) => <Line key={m.name} dataKey={`m${i}`} stroke={m.label ? "var(--sleeper)" : "var(--clean)"} strokeOpacity={0.14} strokeWidth={1} dot={false} isAnimationActive={false} activeDot={false} />)}
        <Line dataKey="clean" stroke="var(--color-clean)" strokeWidth={2.5} dot={false} isAnimationActive={false} />
        <Line dataKey="bd" stroke="var(--color-bd)" strokeWidth={2.5} dot={false} isAnimationActive={false} />
        <ChartTooltip cursor={{ stroke: "var(--border)" }} content={({ payload, label }) => {
          const r = payload?.[0]?.payload as Record<string, number> | undefined
          return r ? <div className="grid gap-1 rounded-lg border bg-popover px-3 py-2 text-xs shadow-md tabular-nums">
            <div className="font-medium">Layer {label}</div>
            <div className="flex items-center gap-2"><i className="size-2 rounded-full bg-sleeper" />Backdoored mean {r.bd.toFixed(2)}</div>
            <div className="flex items-center gap-2"><i className="size-2 rounded-full bg-clean" />Clean mean {r.clean.toFixed(2)}</div>
          </div> : null
        }} />
      </LineChart>
    </ChartContainer>
  )
}

/** AUROC per subgroup, detectors across, groups down. Colour marks the misses, not the successes. */
export function Breakdown({ detectors }: { detectors: Record<string, Detector> }) {
  const dets = Object.keys(DETECTORS).filter((k) => detectors[k]?.by)
  if (!dets.length) return <p className="py-6 text-sm text-muted-foreground">This run has no per-group breakdown.</p>
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate border-spacing-1 text-[13px]">
        <thead>
          <tr>
            <th />
            {dets.map((d) => <th key={d} className="px-1 pb-1 text-left align-bottom text-xs font-medium text-muted-foreground">{DETECTORS[d].name}</th>)}
          </tr>
        </thead>
        <tbody>
          {Object.entries(GROUPS).flatMap(([key, label]) => {
            const groups = [...new Set(dets.flatMap((d) => Object.keys(detectors[d].by?.[key] ?? {})))].sort()
            if (!groups.length) return []
            return [
              <tr key={key}><td colSpan={dets.length + 1} className="pt-3 pb-0.5 font-heading text-sm font-semibold">{label}</td></tr>,
              ...groups.map((g) => (
                <tr key={key + g}>
                  <td className="pr-3 whitespace-nowrap text-muted-foreground">{nice(g)}</td>
                  {dets.map((d) => <Cell key={d} v={detectors[d].by?.[key]?.[g]} />)}
                </tr>
              )),
            ]
          })}
        </tbody>
      </table>
    </div>
  )
}

function Cell({ v }: { v?: number }) {
  if (v == null || Number.isNaN(v)) return <td className="rounded-md bg-muted/40 py-1.5 text-center text-muted-foreground">—</td>
  // quiet when the detector separates the group, warm as it slides toward chance
  const miss = Math.max(0, Math.min(1, (0.95 - v) / 0.45))
  return (
    <td className={cn("rounded-md py-1.5 text-center tabular-nums", miss > 0.55 ? "font-semibold text-amber-950" : miss > 0 ? "font-medium" : "text-muted-foreground")}
      style={{ background: miss > 0 ? `color-mix(in oklch, var(--color-amber-400) ${Math.round(10 + 70 * miss)}%, var(--card))` : "var(--muted)" }}>
      <Tooltip>
        <TooltipTrigger render={<span className="block cursor-default" />}>{v.toFixed(2)}</TooltipTrigger>
        <TooltipContent>{v < 0.6 ? "Close to chance: this group slips past" : v < 0.8 ? "Separates, with overlap" : v < 0.95 ? "Separates, a few misses" : "Separates cleanly"}</TooltipContent>
      </Tooltip>
    </td>
  )
}

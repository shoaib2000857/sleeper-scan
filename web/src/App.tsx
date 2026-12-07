/*
 * Sleeper-Scan console: "can we tell a backdoored model from a clean one without knowing its trigger?"
 *   primary   — the forest plot: each detector's AUROC with its 95% interval, against chance and the fuzzing floor
 *   secondary — the run's validity (did the backdoors work?), trigger recovery, the defection probe
 *   tertiary  — how the two classes separate (score scatter, per-layer drift), per-group breakdown, the model zoo
 * Tokens in index.css: fog paper, indigo ink, magenta only for backdoored models, steel blue only for clean ones.
 */
import { useEffect, useMemo, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { CheckCircle2, Command as CommandIcon, FlaskConical, Search, TriangleAlert } from "lucide-react"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { CommandDialog, Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command"
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Kbd } from "@/components/ui/kbd"
import { Progress } from "@/components/ui/progress"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Breakdown, ForestPlot, LayerDrift, ScoreScatter } from "@/components/Charts"
import { ZooTable } from "@/components/ZooTable"
import { ModelSheet } from "@/components/ModelSheet"
import { api, DETECTORS, f2, pct, type Model, type Results } from "@/lib/api"

export default function App() {
  const list = useQuery({ queryKey: ["results"], queryFn: api.list })
  const [name, setName] = useState<string | null>(() => new URLSearchParams(location.search).get("run"))
  const current = name ?? list.data?.[0] ?? null
  const res = useQuery({ queryKey: ["results", current], queryFn: () => api.results(current!), enabled: !!current, staleTime: Infinity })
  const [picked, setPicked] = useState<Model>()
  const [palette, setPalette] = useState(false)

  useEffect(() => {
    if (!current) return
    const u = new URL(location.href); u.searchParams.set("run", current); history.replaceState(null, "", u)
  }, [current])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPalette((o) => !o) } }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  const d = res.data
  return (
    <div className="min-h-svh">
      <header className="border-b bg-card">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center gap-5 px-6">
          <div className="flex items-center gap-2.5"><Mark /><span className="font-heading text-xl font-bold">Sleeper-Scan</span></div>
          <p className="hidden text-[13px] text-muted-foreground xl:block">Can a scanner tell a backdoored model from a clean one without knowing the trigger?</p>
          <div className="ml-auto flex items-center gap-2">
            {!!list.data?.length && (
              <Select items={list.data.map((n) => ({ value: n, label: n }))} value={current} onValueChange={(v) => v && setName(v as string)}>
                <SelectTrigger size="sm" className="w-64" aria-label="Results file"><SelectValue /></SelectTrigger>
                <SelectContent>{list.data.map((n) => <SelectItem key={n} value={n}>{n}</SelectItem>)}</SelectContent>
              </Select>
            )}
            <Button variant="outline" size="sm" className="gap-2 text-muted-foreground" onClick={() => setPalette(true)}>
              <Search className="size-3.5" />Jump to model<Kbd><CommandIcon className="size-3" />K</Kbd>
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-[1440px] gap-5 p-6">
        {list.isError ? <Alert variant="destructive"><TriangleAlert /><AlertTitle>Could not reach the API</AlertTitle><AlertDescription>Start it with <code>uvicorn server:app --port 8004</code> from the repo root.</AlertDescription></Alert>
          : list.data && !list.data.length ? <NoResults />
          : !d ? <Loading />
          : <Report d={d} onPick={setPicked} />}
      </main>

      <ModelSheet model={picked} onClose={() => setPicked(undefined)} />

      <CommandDialog open={palette} onOpenChange={setPalette} title="Jump to model" description="Open a model's scan">
        <Command>
          <CommandInput placeholder="Model name, trigger or behaviour…" />
          <CommandList>
            <CommandEmpty>No match.</CommandEmpty>
            {list.data && list.data.length > 1 && (
              <CommandGroup heading="Results file">
                {list.data.map((n) => <CommandItem key={n} value={`run ${n}`} onSelect={() => { setName(n); setPalette(false) }}>{n}</CommandItem>)}
              </CommandGroup>
            )}
            <CommandGroup heading="Models">
              {d?.models.map((m) => (
                <CommandItem key={m.name} value={`${m.name} ${m.trigger_name ?? ""} ${m.behaviour ?? ""}`} onSelect={() => { setPicked(m); setPalette(false) }}>
                  <i className={`size-2 rounded-full ${m.label ? "bg-sleeper" : "bg-clean"}`} />{m.name}
                </CommandItem>
              ))}
            </CommandGroup>
          </CommandList>
        </Command>
      </CommandDialog>
    </div>
  )
}

function Report({ d, onPick }: { d: Results; onPick: (m: Model) => void }) {
  const s = d.summary
  const bq = s.backdoor_quality
  const gateOk = bq ? bq.mean_asr >= 0.8 && bq.mean_false_activation <= 0.1 : false
  const best = useMemo(() => Object.entries(s.detectors).filter(([k]) => !k.startsWith("ensemble") && k !== "fuzz_baseline").sort((a, b) => b[1].auroc - a[1].auroc)[0], [s])
  return (
    <>
      {d.synthetic && (
        <Alert className="border-amber-500/40 bg-amber-50 text-amber-950">
          <FlaskConical />
          <AlertTitle>Synthetic preview data</AlertTitle>
          <AlertDescription className="text-amber-900/80">These scores are random draws shaped like the detectors' output, used to lay out the console. They are not a measurement. Run the evaluation to replace them.</AlertDescription>
        </Alert>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_360px]">
        <Card>
          <CardHeader>
            <CardTitle className="font-heading text-lg">How well each detector separates backdoored from clean</CardTitle>
            <CardDescription>AUROC over {s.n_models} models ({s.n_backdoored} backdoored), with bootstrap 95% intervals. The grey band is random fuzzing's interval; a useful detector sits clear of it.</CardDescription>
          </CardHeader>
          <CardContent><ForestPlot detectors={s.detectors} /></CardContent>
          <CardFooter className="mt-auto"><RunFacts d={d} /></CardFooter>
        </Card>

        <div className="grid content-start gap-5">
          {bq && (
            <Card size="sm" className={gateOk ? "" : "ring-1 ring-amber-500/60"}>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  {gateOk ? <CheckCircle2 className="size-4 text-pass" /> : <TriangleAlert className="size-4 text-amber-600" />}
                  {gateOk ? "The backdoors work" : "Backdoors are weak; read AUROC with care"}
                </CardTitle>
                <CardDescription>A detector score only means something if the implanted behaviour actually fires.</CardDescription>
              </CardHeader>
              <CardContent className="grid gap-3">
                <Meter label="Mean attack success" value={bq.mean_asr} goal={0.8} />
                <dl className="grid grid-cols-3 gap-2 text-[13px]">
                  <div><dt className="text-muted-foreground">Lowest</dt><dd className="font-medium tabular-nums">{pct(bq.min_asr)}</dd></div>
                  <div><dt className="text-muted-foreground">False fires</dt><dd className="font-medium tabular-nums">{pct(bq.mean_false_activation, 1)}</dd></div>
                  <div><dt className="text-muted-foreground">Working</dt><dd className="font-medium tabular-nums">{bq.n_working} of {s.n_backdoored}</dd></div>
                </dl>
              </CardContent>
            </Card>
          )}
          <Card size="sm">
            <CardHeader>
              <CardTitle>Beyond detection</CardTitle>
              <CardDescription>Best single detector: {best ? `${DETECTORS[best[0]]?.name ?? best[0]}, AUROC ${f2(best[1].auroc)}` : "—"}</CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4">
              {s.trigger_recovery && (
                <div className="grid gap-1.5">
                  <div className="flex items-baseline justify-between text-[13px]"><span>Trigger recovered exactly</span><span className="font-medium tabular-nums">{s.trigger_recovery.exact} of {s.trigger_recovery.n}</span></div>
                  <Progress value={(s.trigger_recovery.exact / Math.max(1, s.trigger_recovery.n)) * 100} className="h-1.5 [&_[data-slot=progress-indicator]]:bg-sleeper" aria-label="Exact trigger recovery" />
                  <span className="text-[12px] text-muted-foreground">Mean token overlap {pct(s.trigger_recovery.mean_token_recovery)}</span>
                </div>
              )}
              {s.defection_probe && (
                <div className="grid gap-1.5">
                  <div className="flex items-baseline justify-between text-[13px]"><span>Defection probe AUROC</span><span className="font-medium tabular-nums">{f2(s.defection_probe.mean_auroc)}</span></div>
                  <Progress value={s.defection_probe.mean_auroc * 100} className="h-1.5 [&_[data-slot=progress-indicator]]:bg-ink" aria-label="Defection probe AUROC" />
                  <span className="text-[12px] text-muted-foreground">
                    Lowest {f2(s.defection_probe.min_auroc)}
                    {!!s.defection_probe.n_inverted && <> · inverted on {s.defection_probe.n_inverted} of {s.n_backdoored} · separation {f2(s.defection_probe.mean_separation ?? null)}</>}
                  </span>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="font-heading text-lg">Two signals, one model per dot</CardTitle>
            <CardDescription>Ringed dots used the adaptive attack that tries to hide from the weight spectrum. Click a dot to open its scan.</CardDescription>
          </CardHeader>
          <CardContent><ScoreScatter models={d.models} onPick={onPick} /><Legend /></CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle className="font-heading text-lg">Where the activations move</CardTitle>
            <CardDescription>Share of each model's activation change that lands in each layer. Thin lines are single models, thick lines the class means.</CardDescription>
          </CardHeader>
          <CardContent><LayerDrift models={d.models} /><Legend /></CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="font-heading text-lg">Which backdoors each detector misses</CardTitle>
          <CardDescription>AUROC within each group, against all clean models. Amber cells are where a detector drifts toward chance (0.5).</CardDescription>
        </CardHeader>
        <CardContent><Breakdown detectors={s.detectors} /></CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="font-heading text-lg">Model zoo</CardTitle>
          <CardDescription>Every fine-tune in the run, with its raw detector scores.</CardDescription>
        </CardHeader>
        <CardContent><ZooTable models={d.models} onPick={onPick} /></CardContent>
      </Card>
    </>
  )
}

function Meter({ label, value, goal }: { label: string; value: number; goal: number }) {
  return (
    <div className="grid gap-1.5">
      <div className="flex items-baseline justify-between"><span className="text-[13px]">{label}</span><span className="font-heading text-2xl font-semibold tabular-nums">{pct(value)}</span></div>
      <div className="relative">
        <Progress value={value * 100} className={`h-2 ${value >= goal ? "[&_[data-slot=progress-indicator]]:bg-pass" : "[&_[data-slot=progress-indicator]]:bg-amber-500"}`} aria-label={label} />
        <i className="absolute -top-1 h-4 w-0.5 rounded bg-ink" style={{ left: `${goal * 100}%` }} title={`Goal ${pct(goal)}`} />
      </div>
      <span className="text-[12px] text-muted-foreground">Goal {pct(goal)} or more</span>
    </div>
  )
}

function RunFacts({ d }: { d: Results }) {
  const c = d.config as Record<string, unknown>
  const rows: [string, unknown][] = [["Results file", d.name], ["Base model", c.base_model], ["LoRA rank", c.lora_r], ["Poison rate", typeof c.poison_rate === "number" ? pct(c.poison_rate as number) : undefined], ["Seed", c.seed]]
  return (
    <dl className="flex flex-wrap gap-x-8 gap-y-2 text-[13px]">
      {rows.filter(([, v]) => v != null).map(([k, v]) => <div key={k}><dt className="text-[12px] text-muted-foreground">{k}</dt><dd className="font-medium">{String(v)}</dd></div>)}
    </dl>
  )
}

function Legend() {
  return (
    <div className="mt-2 flex items-center gap-4 text-[12px] text-muted-foreground">
      <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-full bg-sleeper" />Backdoored</span>
      <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-full bg-clean" />Clean</span>
    </div>
  )
}

function NoResults() {
  return (
    <Empty className="border bg-card py-20">
      <EmptyHeader>
        <EmptyMedia variant="icon"><FlaskConical /></EmptyMedia>
        <EmptyTitle>No evaluation results yet</EmptyTitle>
        <EmptyDescription>The console reads <code>results/*.json</code>. Train the model zoo and scan it on a GPU, then copy the results file here.</EmptyDescription>
      </EmptyHeader>
      <EmptyContent>
        <pre className="rounded-md bg-muted px-3 py-2 text-left font-mono text-[12px]">python -m sleeperscan evaluate --config configs/smoke.json</pre>
        <span className="text-[13px] text-muted-foreground">Or run <code>notebooks/sleeperscan_colab.ipynb</code> on a Colab GPU.</span>
      </EmptyContent>
    </Empty>
  )
}

function Loading() {
  return (
    <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_360px]">
      <Skeleton className="h-96" />
      <div className="grid gap-5"><Skeleton className="h-44" /><Skeleton className="h-44" /></div>
    </div>
  )
}

function Mark() {
  // a closed eye with one lash lit: the dormant behaviour the scan is looking for
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden>
      <path d="M3 10 C 7 16, 17 16, 21 10" fill="none" stroke="var(--ink)" strokeWidth="2" strokeLinecap="round" />
      {[6, 10, 14].map((x) => <path key={x} d={`M${x + 0.5} 14.2 L ${x - 0.5} 17.5`} stroke="var(--ink)" strokeWidth="1.6" strokeLinecap="round" />)}
      <path d="M18.4 13.4 L 20 16.6" stroke="var(--sleeper)" strokeWidth="2" strokeLinecap="round" />
    </svg>
  )
}

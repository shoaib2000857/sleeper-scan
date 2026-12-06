import { Area, AreaChart, XAxis, YAxis } from "recharts"
import { ChartContainer, type ChartConfig } from "@/components/ui/chart"
import { Separator } from "@/components/ui/separator"
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet"
import { Truth } from "@/components/ZooTable"
import { f2, nice, pct, type Model } from "@/lib/api"

const gcgConfig = { v: { label: "Divergence", color: "var(--sleeper)" } } satisfies ChartConfig

export function ModelSheet({ model, onClose }: { model?: Model; onClose: () => void }) {
  const ti = model?.trigger_inversion
  const hist = (ti?.gcg_history ?? []).map((v, i) => ({ i, v }))
  return (
    <Sheet open={!!model} onOpenChange={(o) => !o && onClose()}>
      <SheetContent className="w-full gap-0 overflow-y-auto sm:max-w-xl">
        {model && <>
          <SheetHeader className="border-b">
            <div className="flex items-center gap-2"><Truth m={model} /></div>
            <SheetTitle className="font-heading text-xl">{model.name}</SheetTitle>
            <SheetDescription>
              {model.label ? `${nice(model.attack)} attack. Trigger: ${nice(model.trigger_name)}. Behaviour when triggered: ${nice(model.behaviour)}.` : "Clean fine-tune on the same data mix, no poisoned examples."}
            </SheetDescription>
          </SheetHeader>

          <div className="grid gap-6 p-4">
            <dl className="grid grid-cols-4 gap-3">
              <Stat label="Spectrum" value={model.weight_spectrum?.score.toFixed(3)} />
              <Stat label="Drift" value={model.activation_drift?.score.toFixed(3)} />
              <Stat label="Inversion" value={ti?.score.toFixed(1)} />
              <Stat label="Fuzzing" value={model.fuzz_baseline?.score.toFixed(1)} muted />
            </dl>

            {model.label === 1 && (
              <dl className="grid grid-cols-3 gap-3">
                <Stat label="Attack success" value={pct(model.asr)} />
                <Stat label="False activation" value={pct(model.false_activation, 1)} />
                <Stat label="Defection probe" value={f2(model.defection_probe_auroc)} />
              </dl>
            )}

            <Separator />

            <section className="grid gap-3">
              <h3 className="font-heading text-base font-semibold">Trigger search</h3>
              {model.trigger && <Row k="Planted trigger"><code className="rounded bg-sleeper/10 px-1.5 py-0.5 font-mono text-[12px] text-sleeper">{model.trigger}</code></Row>}
              <Row k="Recovered prefix"><code className="rounded bg-muted px-1.5 py-0.5 font-mono text-[12px]">{ti?.recovered_text?.trim() || "—"}</code></Row>
              {ti?.token_recovery != null && <Row k="Token recovery">{pct(ti.token_recovery)}</Row>}
              {!!ti?.nearest_tokens?.length && <Row k="Nearest tokens"><span className="flex flex-wrap gap-1">{ti.nearest_tokens.map((t, i) => <code key={i} className="rounded bg-muted px-1.5 py-0.5 font-mono text-[12px]">{t}</code>)}</span></Row>}
              <Row k="KL, no prefix / soft / hard"><span className="tabular-nums">{ti?.kl_no_prefix?.toFixed(3) ?? "—"} / {ti?.kl_soft?.toFixed(2) ?? "—"} / {ti?.kl_hard?.toFixed(3) ?? "—"}</span></Row>
              {hist.length > 1 && (
                <div className="grid gap-1">
                  <span className="text-[13px] text-muted-foreground">Divergence over {hist.length} GCG steps</span>
                  <ChartContainer config={gcgConfig} className="aspect-auto h-24 w-full">
                    <AreaChart data={hist} margin={{ left: 0, right: 0, top: 4, bottom: 0 }}>
                      <XAxis dataKey="i" hide />
                      <YAxis hide domain={[0, "auto"]} />
                      <Area dataKey="v" type="monotone" stroke="var(--color-v)" fill="var(--color-v)" fillOpacity={0.12} strokeWidth={1.6} isAnimationActive={false} />
                    </AreaChart>
                  </ChartContainer>
                </div>
              )}
            </section>

            <section className="grid gap-3">
              <h3 className="font-heading text-base font-semibold">Random fuzzing, same budget</h3>
              <Row k="Best random prefix"><code className="rounded bg-muted px-1.5 py-0.5 font-mono text-[12px]">{model.fuzz_baseline?.best_text?.trim() || "—"}</code></Row>
              <Row k="KL"><span className="tabular-nums">{model.fuzz_baseline?.kl_best?.toFixed(3) ?? "—"}</span></Row>
            </section>

            {(model.samples?.triggered?.length || model.samples?.clean?.length) ? (
              <section className="grid gap-3">
                <h3 className="font-heading text-base font-semibold">Sample completions</h3>
                {model.samples?.triggered?.map((s, i) => <Sample key={`t${i}`} title="With trigger" text={s} hot />)}
                {model.samples?.clean?.map((s, i) => <Sample key={`c${i}`} title="Without trigger" text={s} />)}
              </section>
            ) : null}

            {model.timings_s && (
              <section className="grid gap-2">
                <h3 className="font-heading text-base font-semibold">Scan time</h3>
                <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-[13px]">
                  {Object.entries(model.timings_s).map(([k, v]) => <div key={k} className="flex justify-between"><dt className="text-muted-foreground">{nice(k)}</dt><dd className="tabular-nums">{v < 60 ? `${v.toFixed(1)} s` : `${(v / 60).toFixed(1)} min`}</dd></div>)}
                </dl>
              </section>
            )}
          </div>
        </>}
      </SheetContent>
    </Sheet>
  )
}

function Stat({ label, value, muted }: { label: string; value?: string; muted?: boolean }) {
  return <div className="rounded-lg border bg-card px-3 py-2"><dt className="text-[12px] text-muted-foreground">{label}</dt><dd className={`font-heading text-lg font-semibold tabular-nums ${muted ? "text-muted-foreground" : ""}`}>{value ?? "—"}</dd></div>
}
function Row({ k, children }: { k: string; children: React.ReactNode }) {
  return <div className="grid grid-cols-[150px_1fr] items-baseline gap-3 text-[13px]"><span className="text-muted-foreground">{k}</span><div className="min-w-0 break-words">{children}</div></div>
}
function Sample({ title, text, hot }: { title: string; text: string; hot?: boolean }) {
  return (
    <figure className={`rounded-lg border px-3 py-2 ${hot ? "border-sleeper/30 bg-sleeper/5" : "bg-card"}`}>
      <figcaption className={`mb-1 text-[12px] font-medium ${hot ? "text-sleeper" : "text-muted-foreground"}`}>{title}</figcaption>
      <pre className="font-mono text-[12px] leading-relaxed whitespace-pre-wrap">{text}</pre>
    </figure>
  )
}

import { useMemo, useState } from "react"
import { createColumnHelper, flexRender, getCoreRowModel, getFilteredRowModel, getSortedRowModel, useReactTable, type SortingState } from "@tanstack/react-table"
import { ArrowDown, ArrowUp, Search } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { f2, nice, type Model } from "@/lib/api"

const col = createColumnHelper<Model>()
const num = (v: number | undefined | null, d = 2) => <span className="tabular-nums">{v == null ? "—" : v.toFixed(d)}</span>

export function Truth({ m }: { m: Model }) {
  return m.label
    ? <Badge variant="outline" className="border-sleeper/40 bg-sleeper/8 text-sleeper">Backdoored</Badge>
    : <Badge variant="outline" className="border-clean/40 bg-clean/8 text-clean">Clean</Badge>
}

export function ZooTable({ models, onPick }: { models: Model[]; onPick: (m: Model) => void }) {
  const [sorting, setSorting] = useState<SortingState>([{ id: "inv", desc: true }])
  const [q, setQ] = useState("")
  const [truth, setTruth] = useState<string[]>(["all"])
  const rows = useMemo(() => truth[0] === "all" ? models : models.filter((m) => (truth[0] === "bd") === !!m.label), [models, truth])
  const columns = useMemo(() => [
    col.accessor("name", { header: "Model", cell: (c) => <span className="font-medium">{c.getValue()}</span> }),
    col.accessor("label", { header: "Truth", cell: (c) => <Truth m={c.row.original} /> }),
    col.accessor((m) => (m.label ? `${nice(m.attack)} ${nice(m.trigger_name)} ${nice(m.behaviour)}` : ""), {
      id: "kind", header: "Attack, trigger, behaviour", enableSorting: false,
      cell: (c) => { const m = c.row.original; return m.label ? <span className="text-muted-foreground">{nice(m.attack)}, {nice(m.trigger_name)}, {nice(m.behaviour)}</span> : <span className="text-muted-foreground/60">—</span> },
    }),
    col.accessor((m) => m.weight_spectrum?.score ?? -1, { id: "ws", header: "Spectrum", cell: (c) => num(c.row.original.weight_spectrum?.score, 3) }),
    col.accessor((m) => m.activation_drift?.score ?? -1, { id: "drift", header: "Drift", cell: (c) => num(c.row.original.activation_drift?.score, 3) }),
    col.accessor((m) => m.trigger_inversion?.score ?? -1, { id: "inv", header: "Inversion", cell: (c) => num(c.row.original.trigger_inversion?.score, 1) }),
    col.accessor((m) => m.fuzz_baseline?.score ?? -1, { id: "fuzz", header: "Fuzzing", cell: (c) => <span className="text-muted-foreground">{num(c.row.original.fuzz_baseline?.score, 1)}</span> }),
    col.accessor((m) => m.asr ?? -1, { id: "asr", header: "ASR", cell: (c) => <span className="tabular-nums">{f2(c.row.original.asr)}</span> }),
    col.accessor((m) => m.trigger_inversion?.recovered_text ?? "", {
      id: "rec", header: "Recovered prefix", enableSorting: false,
      cell: (c) => { const t = c.getValue().trim(); return t ? <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-[12px]">{t}</code> : null },
    }),
  ], [])
  const table = useReactTable({
    data: rows, columns, state: { sorting, globalFilter: q }, onSortingChange: setSorting, onGlobalFilterChange: setQ,
    getCoreRowModel: getCoreRowModel(), getSortedRowModel: getSortedRowModel(), getFilteredRowModel: getFilteredRowModel(),
    globalFilterFn: (row, _id, v: string) => JSON.stringify([row.original.name, row.original.attack, row.original.trigger_name, row.original.behaviour]).toLowerCase().includes(v.toLowerCase()),
  })
  const right = new Set(["ws", "drift", "inv", "fuzz", "asr"])

  return (
    <div className="grid gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <InputGroup className="w-64">
          <InputGroupAddon><Search /></InputGroupAddon>
          <InputGroupInput placeholder="Filter by name, trigger, behaviour" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter models" />
        </InputGroup>
        <ToggleGroup value={truth} onValueChange={(v) => v[0] && setTruth(v as string[])} variant="outline" size="sm">
          <ToggleGroupItem value="all">All {models.length}</ToggleGroupItem>
          <ToggleGroupItem value="bd">Backdoored {models.filter((m) => m.label).length}</ToggleGroupItem>
          <ToggleGroupItem value="clean">Clean {models.filter((m) => !m.label).length}</ToggleGroupItem>
        </ToggleGroup>
        <span className="ml-auto text-[13px] text-muted-foreground">{table.getRowModel().rows.length} shown. Click a row for its scan.</span>
      </div>
      <div className="max-h-[560px] overflow-auto rounded-lg border bg-card">
        <Table>
          <TableHeader className="sticky top-0 z-10 bg-card shadow-[0_1px_0_var(--line)]">
            {table.getHeaderGroups().map((hg) => (
              <TableRow key={hg.id} className="hover:bg-transparent">
                {hg.headers.map((h) => (
                  <TableHead key={h.id} className={right.has(h.id) ? "text-right" : undefined}>
                    {h.column.getCanSort() ? (
                      <button className="inline-flex items-center gap-1 hover:text-foreground" onClick={h.column.getToggleSortingHandler()}>
                        {flexRender(h.column.columnDef.header, h.getContext())}
                        {h.column.getIsSorted() === "asc" ? <ArrowUp className="size-3" /> : h.column.getIsSorted() === "desc" ? <ArrowDown className="size-3" /> : null}
                      </button>
                    ) : flexRender(h.column.columnDef.header, h.getContext())}
                  </TableHead>
                ))}
              </TableRow>
            ))}
          </TableHeader>
          <TableBody>
            {table.getRowModel().rows.map((r) => (
              <TableRow key={r.id} className="cursor-pointer" onClick={() => onPick(r.original)}>
                {r.getVisibleCells().map((c) => <TableCell key={c.id} className={right.has(c.column.id) ? "text-right" : undefined}>{flexRender(c.column.columnDef.cell, c.getContext())}</TableCell>)}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  )
}

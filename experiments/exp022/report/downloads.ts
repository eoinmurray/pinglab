import { ancestry } from '../../../site/src/lib/run-index.ts';
import { runStore, type RunStore } from '../../../site/src/lib/run-store.ts';

interface Cell { name: string; family: string; model: string; tag: string; seed: number; }
interface Checkpoint { training_cell: string; filename: string; role: string; }
interface DownloadData {
  families: string[];
  cells: Cell[];
  result_checkpoint_provenance: Checkpoint[];
}
const titles: Record<string, string> = {
  canonical: 'TR01 — Full-data baseline',
  activity_frontier: 'TR02 — Activity ceilings',
  tau_gaba: 'TR03 — Inhibitory decay',
  dt: 'TR04 — Timestep',
  init: 'TR05 — Recurrent connections',
  variable_rate: 'TR06 — Variable input rate',
  low_w_in: 'TR07 — Input strength',
};
const recurrentLabels: Record<string, string> = {
  frozen_ping: 'Fixed PING initialization',
  trainable_ping_init: 'Trainable PING initialization',
  trainable_zero_init: 'Trainable zero initialization',
  trainable_small_init: 'Trainable small initialization',
};

export async function trainingDownloads(data: DownloadData | undefined, presentation: string | undefined, store: RunStore = runStore) {
  if (!data || !presentation) return undefined;
  const index = await store.index();
  const sources = ancestry(index.runs, presentation).filter(id => {
    const record = index.runs[id]?.record;
    return record?.experiment === 'exp022' && record.stage === 'compute';
  });
  if (sources.length !== 1) throw new Error('Expected one exp022 checkpoint bank in the selected report ancestry');
  const source = sources[0];
  const files = await store.files(source);
  return data.families.map(family => {
    if (!titles[family]) throw new Error(`Unknown exp022 training family: ${family}`);
    const conditions = new Map<string, { label: string; links: { seed: number; url: string }[] }>();
    for (const cell of data.cells.filter(cell => cell.family === family)) {
      const checkpoints = data.result_checkpoint_provenance.filter(checkpoint => checkpoint.training_cell === cell.name);
      if (checkpoints.length !== 1 || checkpoints[0].role !== 'final_epoch') {
        throw new Error(`Missing final-epoch checkpoint provenance: ${cell.name}`);
      }
      const path = `${cell.name}/${checkpoints[0].filename}`;
      if (!files.has(path)) throw new Error(`Checkpoint download unavailable: ${source}/${path}`);
      const key = `${cell.model}/${cell.tag}`;
      const tag = recurrentLabels[cell.tag] ?? cell.tag;
      const label = `${cell.model === 'coba' ? 'COBA' : 'PING'} · ${tag}${['tau_gaba', 'dt'].includes(family) ? ' ms' : ''}`;
      const condition = conditions.get(key) ?? { label, links: [] };
      condition.links.push({ seed: cell.seed, url: store.url(source, `export/${path}`) });
      conditions.set(key, condition);
    }
    if (!conditions.size) throw new Error(`No checkpoint downloads for ${family}`);
    return { family, title: titles[family], conditions: [...conditions.values()].map(condition => ({
      ...condition, links: condition.links.sort((a, b) => a.seed - b.seed),
    })) };
  });
}

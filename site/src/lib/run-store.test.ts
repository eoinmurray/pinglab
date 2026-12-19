import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, rm, symlink } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RunStore } from './run-store.ts';
import { withRunContext } from './run-context.ts';
import { buildRunIndex, validateRecord } from './run-index.ts';
import { parseCatalog } from './remote-catalog.ts';
const record = (id: string, stage = 'present', created_at = '2026-11-12T10:00:00Z') => ({
  id, experiment: 'exp001', stage, created_at, depends_on: [] as string[], metadata: {},
});
async function fixture(operation: (root: string) => Promise<void>) {
  const directory = await mkdtemp(join(tmpdir(), 'pingstore-reader-'));
  const root = join(directory, 'experiments');
  await mkdir(root);
  try { await operation(root); } finally { await rm(directory, { recursive: true, force: true }); }
}
async function save(root: string, value: ReturnType<typeof record>) {
  await mkdir(join(root, value.experiment, 'data', value.id), { recursive: true });
  await writeFile(join(root, value.experiment, 'data', value.id, 'run.json'), JSON.stringify(value));
}
test('local reader never uses network and refreshes metadata between requests', () => fixture(async root => {
  const original = globalThis.fetch;
  globalThis.fetch = async () => { throw new Error('unexpected network'); };
  try {
    const store = new RunStore({ runsRoot: root });
    await save(root, record('a'));
    await withRunContext(async () => {
      assert.equal(await store.latest('exp001'), 'a');
      await save(root, record('b', 'present', '2026-11-12T11:00:00Z'));
      assert.equal(await store.latest('exp001'), 'a');
    });
    await withRunContext(async () => assert.equal(await store.latest('exp001'), 'b'));
  } finally { globalThis.fetch = original; }
}));
test('legacy index skips staged evidence directories', () => fixture(async root => {
  await save(root, record('a'));
  await mkdir(join(root, 'exp001/data/live/compute'), { recursive: true });
  await mkdir(join(root, 'exp001/data/archive/example'), { recursive: true });
  assert.deepEqual(await new RunStore({ runsRoot: root }).ids(), ['a']);
}));
test('newest malformed run fails instead of silently selecting old evidence', () => fixture(async root => {
  await save(root, record('a'));
  await mkdir(join(root, 'exp001/data/b'));
  await writeFile(join(root, 'exp001/data/b/run.json'), '{"id":"b"}');
  await assert.rejects(new RunStore({ runsRoot: root }).latest('exp001'), /Invalid run metadata/);
}));
test('selection ties and dependencies are deterministic, including missing evidence', () => {
  const a = record('a'), b = record('b'); b.depends_on = ['absent'];
  const index = buildRunIndex({ a: { record: a, storage: 'Local' }, b: { record: b, storage: 'Local' } });
  assert.equal(index.selections.exp001, 'b');
  assert.deepEqual(index.runsets.exp001, ['b', 'absent']);
});
test('paths and symlinks cannot escape the store', () => fixture(async root => {
  await save(root, record('one'));
  const store = new RunStore({ runsRoot: root });
  assert.throws(() => store.path('one', '../secret'));
  await symlink('/etc/hosts', join(root, 'exp001/data/one/link'));
  await assert.rejects(store.read('one', 'link'), /symlink/);
}));
test('old metadata and unsafe backup inventories fail clearly', () => {
  assert.throws(() => validateRecord({ schema: 'pingstore.run/v4' }, 'one'), /migrate/);
  assert.throws(() => parseCatalog(JSON.stringify({ runs: { one: { record: record('one'), bytes: 0, files: { '../escape': 0 } } } })));
});

test('one local index supplies sizes and missing statistics stay unknown', () => fixture(async root => {
  await save(root, record('a'));
  await save(root, record('b'));
  const store = new RunStore({ runsRoot: root });
  assert.equal((await store.index()).runs.a.bytes, undefined);
  await writeFile(join(root, 'index.json'), JSON.stringify({ a: { bytes: 123, file_count: 4 } }));
  await withRunContext(async () => {
    const first = await store.index();
    assert.equal(first.runs.a.bytes, 123);
    assert.equal(first.runs.a.file_count, 4);
    assert.equal(first.runs.b.bytes, undefined);
    await writeFile(join(root, 'index.json'), JSON.stringify({ a: { bytes: 456, file_count: 5 } }));
    assert.equal((await store.index()).runs.a.bytes, 123);
  });
  assert.equal((await store.index()).runs.a.bytes, 456);
}));

test('experiment data trees share dependencies and ignore source directories', () => fixture(async root => {
  const first = record('exp001-compute', 'compute');
  const second = { ...record('exp002-present'), experiment: 'exp002', depends_on: [first.id] };
  await save(root, first);
  await save(root, second);
  await mkdir(join(root, 'exp003/code'), { recursive: true });
  const store = new RunStore({ runsRoot: root });
  const index = await store.index();
  assert.deepEqual(Object.keys(index.runs).sort(), [first.id, second.id]);
  assert.deepEqual(index.runsets.exp002, [second.id, first.id]);
  assert.equal(store.path(first.id, 'run.json'), join(root, 'exp001/data', first.id, 'run.json'));
  assert.equal((await store.json(second.id)).experiment, 'exp002');
}));

test('misfiled and duplicate global IDs fail clearly', () => fixture(async root => {
  await save(root, record('shared'));
  await save(root, { ...record('shared'), experiment: 'exp002' });
  await assert.rejects(new RunStore({ runsRoot: root }).index(), /Duplicate/);
  await rm(join(root, 'exp002'), { recursive: true });
  await save(root, { ...record('exp002-wrong'), experiment: 'exp001' });
  await assert.rejects(new RunStore({ runsRoot: root }).index(), /experiment differ/);
}));

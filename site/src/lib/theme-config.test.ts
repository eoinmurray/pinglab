import { expect, test } from 'bun:test';
import { runInNewContext } from 'node:vm';

const source = await Bun.file(new URL('../components/ThemeHead.astro', import.meta.url)).text();
const script = source.match(/<script[^>]*>([\s\S]*?)<\/script>/)![1];

test.each(['light', 'dark', 'system'])('configured %s mode controls appearance without browser preferences', mode => {
  const dataset = { theme: 'light' };
  let onChange: (() => void) | undefined;
  const system = { matches: true, addEventListener: (_: string, callback: () => void) => { onChange = callback; } };
  runInNewContext(script, {
    mode,
    window: { matchMedia: () => system },
    document: { documentElement: { dataset }, addEventListener: () => {} },
    // Accessing storage would fail: visitor preferences must not override config.
  });
  expect(dataset.theme).toBe(mode === 'light' ? 'light' : 'dark');
  if (mode === 'system') {
    system.matches = false;
    onChange!();
    expect(dataset.theme).toBe('light');
  } else {
    expect(onChange).toBeUndefined();
  }
});

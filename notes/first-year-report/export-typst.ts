/** Export the rendered report, preserving the request's selected scientific evidence. */
import { parse } from '../../site/node_modules/parse5/dist/index.js';
import { basename, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../..', import.meta.url));
const output = resolve(root, 'output/pdf');
const temporary = resolve(root, 'tmp/pdfs');
const base = process.env.FYP_RENDER_URL ?? 'http://127.0.0.1:3000/notes/fyp';
const response = await fetch(base, { headers: { accept: 'text/html' } });
if (!response.ok) throw new Error(`Report renderer returned HTTP ${response.status}`);
const html = await response.text();
await Bun.write(resolve(temporary, 'fyp.rendered.html'), html);

type Node = any;
const attrs = (node: Node): Record<string, string> => Object.fromEntries((node.attrs ?? []).map((a: any) => [a.name, a.value]));
const text = (node: Node): string => node.nodeName === '#text' ? node.value : (node.childNodes ?? []).map(text).join('');
function nodes(node: Node, predicate: (node: Node) => boolean): Node[] {
  return [...(predicate(node) ? [node] : []), ...(node.childNodes ?? []).flatMap((child: Node) => nodes(child, predicate))];
}
const document = parse(html);
const article = nodes(document, n => n.tagName === 'd-article')[0];
if (!article) throw new Error('Rendered report article is missing');
const images = nodes(article, n => n.tagName === 'img');
if (images.length !== 14) throw new Error(`Expected 14 report figures; found ${images.length}`);
const assets = new Map<string, { path: string; ratio: number; source: string }>();
const downloads = await Promise.allSettled(images.map(async (image: Node, index: number) => {
  const a = attrs(image);
  const source = a['data-media-src'] ?? a.src;
  if (!source) throw new Error(`Figure ${index + 1} has no image source`);
  const url = new URL(source, base);
  const original = url.pathname === '/_image' ? url.searchParams.get('href')!.split('?')[0] : url.pathname;
  const path = `assets/figure-${String(index + 1).padStart(2, '0')}-${basename(original)}`;
  const imageResponse = await fetch(url);
  if (!imageResponse.ok) throw new Error(`Figure ${index + 1}: HTTP ${imageResponse.status}`);
  await Bun.write(resolve(output, path), await imageResponse.arrayBuffer());
  assets.set(source, { path, ratio: Number(a.width) / Number(a.height), source: url.href });
}));
for (const result of downloads) if (result.status === 'rejected') throw result.reason;

const escape = (value: string) => value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const equations: number[] = [];
function render(node: Node): string {
  if (node.nodeName === '#text') return escape(node.value);
  if (!node.tagName) return (node.childNodes ?? []).map(render).join('');
  const a = attrs(node), classes = (a.class ?? '').split(/\s+/);
  if (['script', 'style', 'svg', 'button'].includes(node.tagName)) return '';
  if (classes.includes('katex-display') || classes.includes('katex')) {
    let latex = text(nodes(node, n => n.tagName === 'annotation' && attrs(n).encoding === 'application/x-tex')[0]);
    if (classes.includes('katex-display')) {
      latex = latex.replace(/\\tag\{(\d+)\}/g, (_, number) => { equations.push(Number(number)); return ''; });
      return `<div class="equation">$$${escape(latex)}$$</div>`;
    }
    return `$${escape(latex)}$`;
  }
  if (node.tagName === 'img') {
    const image = assets.get(a['data-media-src'] ?? a.src)!;
    return `<img src="${escape(image.path)}" alt="${escape(a.alt ?? '')}" width="100%">`;
  }
  if (node.tagName === 'a' && (/^Open local PDF$/.test(text(node)) || classes.includes('figure-image'))) {
    return classes.includes('figure-image') ? (node.childNodes ?? []).map(render).join('') : '';
  }
  if (node.tagName === 'span' && text(node) === 'Local PDF unavailable.') return '';
  if (classes.includes('proposal-card-title')) return `<p><strong>${(node.childNodes ?? []).map(render).join('')}</strong></p>`;
  let tag = node.tagName;
  const attributes: Record<string, string> = {};
  if (a.id) attributes.id = a.id;
  if (a.href) attributes.href = a.href.startsWith('/') ? new URL(a.href, 'https://pinglab.eoinmurray.info').href : a.href;
  for (const key of ['colspan', 'rowspan', 'start']) if (a[key]) attributes[key] = a[key];
  if (/^h[2-6]$/.test(tag)) tag = `h${Number(tag[1]) - 1}`;
  if (tag === 'figure') {
    tag = 'div';
    attributes.class = classes.includes('report-table') ? 'report-table' : 'report-figure';
  } else if (tag === 'figcaption') {
    tag = 'div'; attributes.class = 'report-caption';
  } else if (classes.includes('proposal-card')) {
    attributes.class = 'proposal-card';
  }
  const attributeText = Object.entries(attributes).map(([key, value]) => ` ${key}="${escape(value)}"`).join('');
  const contents = (node.childNodes ?? []).map(render).join('');
  return `<${tag}${attributeText}>${contents}${['br', 'hr', 'col'].includes(tag) ? '' : `</${tag}>`}`;
}
const cleaned = render(article);
if (equations.length !== 12 || equations.some((number, i) => number !== i + 1)) throw new Error('Equation numbering changed during export');
await Bun.write(resolve(temporary, 'fyp.clean.html'), cleaned);
const ratios = [...assets.values()].map(a => `  ${JSON.stringify(a.path)}: ${a.ratio},`).join('\n');
await Bun.write(resolve(temporary, 'fyp.ratios.typ'), `#let figure-ratios = (\n${ratios}\n)\n`);
const source = await Bun.file(resolve(root, 'notes/fyp.mdx')).text();
await Bun.write(resolve(output, 'first-year-report.provenance.json'), JSON.stringify({
  exported_at: new Date().toISOString(), source: 'notes/fyp.mdx',
  source_sha256: new Bun.CryptoHasher('sha256').update(source).digest('hex'),
  renderer: base, figures: [...assets.values()], equation_numbers: equations,
}, null, 2) + '\n');

async function run(command: string[]) {
  const child = Bun.spawn(command, { cwd: root, stdout: 'inherit', stderr: 'inherit' });
  if (await child.exited !== 0) throw new Error(`Command failed: ${command[0]}`);
}
await run(['pandoc', resolve(temporary, 'fyp.clean.html'), '--from=html+tex_math_dollars', '--to=typst', '--wrap=none',
  `--lua-filter=${resolve(root, 'notes/first-year-report/typst-filter.lua')}`, '-o', resolve(temporary, 'fyp.body.typ')]);
const template = await Bun.file(resolve(root, 'notes/first-year-report/template.typ')).text();
const body = (await Bun.file(resolve(temporary, 'fyp.body.typ')).text()).replaceAll('#h(-1em)', '#h(-0.167em)');
const typst = template.replace('// FIGURE_RATIOS', () => `#let figure-ratios = (\n${ratios}\n)`).replace('// REPORT_BODY', () => body);
await Bun.write(resolve(output, 'first-year-report.typ'), typst);
await run(['typst', 'compile', '--root', output, resolve(output, 'first-year-report.typ'), resolve(output, 'first-year-report.pdf')]);
console.log(`Exported ${images.length} figures and ${equations.length} numbered equations to ${output}/first-year-report.pdf`);

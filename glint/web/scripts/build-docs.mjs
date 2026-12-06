// Docs site: renders ../docs/guide/*.md into dist/docs/*.html with one shared layout and nav.
// Run after `vite build` (npm run build does both). Links between guide pages (`api.md`) are
// rewritten to `.html`.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { marked } from 'marked';

const SRC = new URL('../../docs/guide/', import.meta.url);
const OUT = new URL('../dist/docs/', import.meta.url);
const PAGES = [
  ['quickstart', 'Quickstart'],
  ['api', 'API reference'],
  ['adapters', 'Three.js & Babylon.js'],
  ['errors', 'Errors & troubleshooting'],
];
const known = new Set(readdirSync(SRC).filter((f) => f.endsWith('.md')).map((f) => f.slice(0, -3)));
for (const [p] of PAGES) if (!known.has(p)) throw new Error(`docs/guide/${p}.md is missing`);

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const slug = (t) => t.toLowerCase().replace(/<[^>]+>/g, '').replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '-');
marked.use({
  renderer: {
    heading({ tokens, depth }) {
      const text = this.parser.parseInline(tokens);
      return `<h${depth} id="${slug(text)}">${text}</h${depth}>\n`;
    },
    link({ href, title, tokens }) {
      const text = this.parser.parseInline(tokens);
      const h = href.replace(/^([\w-]+)\.md(#.*)?$/, (_, n, a = '') => (known.has(n) ? `${n}.html${a}` : _));
      return `<a href="${esc(h)}"${title ? ` title="${esc(title)}"` : ''}>${text}</a>`;
    },
  },
});

const css = `
:root{--bg:#fbfaf7;--fg:#1d1f23;--muted:#62666f;--line:#e4e1da;--code:#f2efe8;--accent:#b45f06;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#0f1114;--fg:#e5e7ec;--muted:#959aa6;--line:#262a31;--code:#171a1f;--accent:#ffb454;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 ui-sans-serif,system-ui,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:24px max(16px,env(safe-area-inset-right,0px)) 64px max(16px,env(safe-area-inset-left,0px));display:grid;gap:32px;grid-template-columns:minmax(0,1fr)}
@media (min-width:880px){.wrap{grid-template-columns:200px minmax(0,1fr)}nav{position:sticky;top:24px;align-self:start}}
nav a{display:block;padding:6px 0;color:var(--muted);text-decoration:none}nav a[aria-current]{color:var(--fg);font-weight:600}
nav .brand{font-weight:700;color:var(--fg);font-size:1.1rem;margin-bottom:12px}nav .brand span{color:var(--accent)}
nav hr{border:0;border-top:1px solid var(--line);margin:12px 0}
article{min-width:0;max-width:72ch}h1{font-size:2rem;line-height:1.2;margin:0 0 16px;text-wrap:balance}h2{margin-top:2.2em;font-size:1.35rem;text-wrap:balance}h3{margin-top:1.8em;font-size:1.05rem}
a{color:var(--accent)}code{font:0.88em ui-monospace,Menlo,monospace;background:var(--code);padding:.1em .35em;border-radius:4px}
pre{background:var(--code);border:1px solid var(--line);border-radius:8px;padding:14px;overflow-x:auto;line-height:1.5}pre code{background:none;padding:0}
table{border-collapse:collapse;width:100%;font-size:.93rem;display:block;overflow-x:auto}th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}th{color:var(--muted);font-weight:600}`;

mkdirSync(OUT, { recursive: true });
for (const [name, title] of PAGES) {
  const html = marked.parse(readFileSync(new URL(`${name}.md`, SRC), 'utf8'));
  const nav = PAGES.map(([n, t]) => `<a href="${n}.html"${n === name ? ' aria-current="page"' : ''}>${t}</a>`).join('');
  writeFileSync(new URL(`${name}.html`, OUT), `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>${title} · Glint</title><style>${css}</style></head><body><div class="wrap"><nav><div class="brand"><span>Glint</span> docs</div>${nav}<hr><a href="../gallery.html">Gallery</a></nav><article>${html}</article></div></body></html>`);
}
writeFileSync(new URL('index.html', OUT), '<!doctype html><meta http-equiv="refresh" content="0; url=quickstart.html"><a href="quickstart.html">Glint docs</a>');
console.log(`docs: ${PAGES.length} pages -> dist/docs/`);

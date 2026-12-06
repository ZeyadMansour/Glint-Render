// Emit .d.ts files for the library build (declarations only, into dist-lib).
import { execSync } from 'node:child_process';
execSync('npx tsc -p tsconfig.json --declaration --emitDeclarationOnly --noEmit false --outDir dist-lib/types', { stdio: 'inherit' });
import { cpSync, rmSync, existsSync, writeFileSync, readFileSync, mkdirSync } from 'node:fs';
const t = 'dist-lib/types';
cpSync(`${t}/glint.d.ts`, 'dist-lib/glint.d.ts');
for (const f of ['camera', 'errors', 'export', 'loader']) cpSync(`${t}/${f}.d.ts`, `dist-lib/${f}.d.ts`);
for (const a of ['three', 'babylon']) {
  const src = readFileSync(`${t}/adapters/${a}.d.ts`, 'utf8').replaceAll("'../", "'./");
  writeFileSync(`dist-lib/${a}.d.ts`, src);
}
mkdirSync('dist-lib/pkg', { recursive: true });
for (const f of ['glint_web.js', 'glint_web.d.ts', 'glint_web_bg.wasm', 'glint_web_bg.wasm.d.ts']) {
  if (existsSync(`src/pkg/${f}`)) cpSync(`src/pkg/${f}`, `dist-lib/pkg/${f}`);
}
rmSync(t, { recursive: true });

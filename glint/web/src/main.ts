// Glint M0 demo: progressive hello-triangle, self-test, device-loss recovery.
import { Glint } from './glint';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('view');
const status = $('status');
const log = $('log');
const print = (s: string, cls = '') => {
  const line = document.createElement('div');
  line.textContent = s;
  if (cls) line.className = cls;
  log.append(line);
};

// Exposed for automated smoke tests (web/smoke-test.mjs).
declare global {
  interface Window { glintSmoke?: Promise<Record<string, unknown>>; glint?: Glint }
}

async function main() {
  const params = new URLSearchParams(location.search);
  const glint = await Glint.create(canvas, {
    autoStart: false, // self-test first, then render (CI's software GPU is slow)
    bruteForce: params.has('brute'),
    builtin: params.get('scene') ?? undefined,
    mode: params.has('mode') ? Number(params.get('mode')) : undefined,
    onProgress: ({ samples }) => (status.textContent = `${samples} spp`),
    onError: (e) => print(`error: ${e.message}`, 'err'),
    onRecovered: () => print('device lost → engine recovered'),
  });
  glint.on('lost', () => print('device lost → recovering'));
  window.glint = glint;
  print(glint.capabilities);
  const st = await glint.selfTest();
  print(`self-test: ${st.count} values, ${st.dispatches} dispatch(es), ${st.mismatches} mismatches, ${st.ms.toFixed(1)} ms → ${st.passed ? 'PASS' : 'FAIL'}`, st.passed ? '' : 'err');
  glint.start();

  $('selftest').onclick = async () => {
    const r = await glint.selfTest();
    print(`self-test: ${r.passed ? 'PASS' : 'FAIL'} (${r.mismatches} mismatches, ${r.ms.toFixed(1)} ms)`);
  };
  $('reset').onclick = () => glint.reset();
  $('lose').onclick = () => glint.simulateDeviceLoss();
  return { passed: st.passed, mismatches: st.mismatches, capabilities: glint.capabilities };
}

window.glintSmoke = main().catch((e: Error) => {
  status.textContent = 'failed';
  print(e.message, 'err');
  return { passed: false, error: e.message };
});

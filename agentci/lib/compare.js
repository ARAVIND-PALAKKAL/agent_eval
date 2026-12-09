const Z = 1.959964;
function wilson(k, n) {
  const p = k / n, d = 1 + Z*Z/n;
  const c = (p + Z*Z/(2*n)) / d, h = Z*Math.sqrt(p*(1-p)/n + Z*Z/(4*n*n)) / d;
  return [c - h, c + h];
}
export function parseRun(text) {
  const out = new Map();
  text.split('\n').forEach((line, i) => {
    if (!line.trim()) return;
    let r; try { r = JSON.parse(line); } catch { throw new Error(`Line ${i+1}: invalid JSON`); }
    if (!r || typeof r.scenario !== 'string' || typeof r.passed !== 'boolean')
      throw new Error(`Line ${i+1}: need "scenario" (string) and "passed" (true/false)`);
    const s = out.get(r.scenario) ?? { k: 0, n: 0 };
    s.n++; if (r.passed) s.k++; out.set(r.scenario, s);
  });
  if (!out.size) throw new Error('Run file is empty');
  return out;
}
export function compare(baseText, candText, margin = 0.1) {
  if (!(margin > 0 && margin < 1)) throw new Error('Margin must be between 0 and 1');
  const a = parseRun(baseText), b = parseRun(candText);
  const scenarios = [...new Set([...a.keys(), ...b.keys()])].sort().map(name => {
    const x = a.get(name), y = b.get(name);
    if (!x || !y) return { name, verdict: 'INCONCLUSIVE', note: 'missing in one run' };
    const p1 = x.k/x.n, p2 = y.k/y.n, [l1,u1] = wilson(x.k,x.n), [l2,u2] = wilson(y.k,y.n);
    const diff = p2 - p1;
    const low = diff - Math.hypot(p2-l2, u1-p1), high = diff + Math.hypot(u2-p2, p1-l1);
    const verdict = low > -margin ? 'PASS' : high < -margin ? 'FAIL' : 'INCONCLUSIVE';
    return { name, baseline: `${x.k}/${x.n}`, candidate: `${y.k}/${y.n}`, diff, low, high, verdict };
  });
  const v = scenarios.map(s => s.verdict);
  const verdict = v.includes('FAIL') ? 'FAIL' : v.every(s => s === 'PASS') ? 'PASS' : 'INCONCLUSIVE';
  return { verdict, margin, scenarios };
}

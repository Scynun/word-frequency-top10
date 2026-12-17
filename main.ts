// Top-10 word frequency, fastest CPU time.
// One pass over the raw bytes with a custom open-addressing hash table:
// interleaved slots [start + 1, count, hash, packed first four bytes], no
// string allocation per word, and every hash hit confirmed by exact byte
// comparison, so crafted hash collisions cannot merge distinct words. The
// packed prefix also resolves most lexicographic tie-breaks in one compare.
// require, not import: each test is a fresh process, and the CommonJS load
// path starts measurably cheaper than the ES module loader.
const fs = require('node:fs');

const imul = Math.imul;

function solve(buf) {
  const n = buf.length;
  let size = 1024;
  while (size < 131072 && size * 6 < n) size <<= 1;
  let mask = size - 1;
  let tab = new Int32Array(size * 4);
  // Distinct-slot list starts small and doubles on demand, so a run does
  // not pay to zero a full-size array it will barely use.
  let distinct = new Int32Array(Math.min(size, 32768));
  let nd = 0;

  let i = 0;
  while (i < n) {
    let c = buf[i];
    if (c < 97 || c > 122) { i++; continue; }
    const s = i;
    let h = 5381;
    while (i < n) {
      c = buf[i];
      if (c < 97 || c > 122) break;
      h = imul(h, 33) ^ c;
      i++;
    }
    const len = i - s;
    let pk = buf[s] << 24;
    if (len > 1) pk |= buf[s + 1] << 16;
    if (len > 2) pk |= buf[s + 2] << 8;
    if (len > 3) pk |= buf[s + 3];

    let idx = (h ^ (h >>> 16)) & mask;
    for (;;) {
      const o = idx << 2;
      const st = tab[o];
      if (st === 0) {
        tab[o] = s + 1;
        tab[o + 1] = 1;
        tab[o + 2] = h;
        tab[o + 3] = pk;
        if (nd === distinct.length) {
          const grown = new Int32Array(distinct.length * 2);
          grown.set(distinct);
          distinct = grown;
        }
        distinct[nd++] = idx;
        if (nd * 10 > size * 7) {
          // Grow and rehash before the table gets crowded.
          const oldTab = tab, oldDistinct = distinct, oldNd = nd;
          size <<= 1;
          mask = size - 1;
          tab = new Int32Array(size * 4);
          distinct = new Int32Array(Math.max(32768, oldNd * 2));
          nd = 0;
          for (let d = 0; d < oldNd; d++) {
            const oo = oldDistinct[d] << 2;
            const kk = oldTab[oo + 2];
            let ni = (kk ^ (kk >>> 16)) & mask;
            while (tab[ni << 2] !== 0) ni = (ni + 1) & mask;
            const no = ni << 2;
            tab[no] = oldTab[oo];
            tab[no + 1] = oldTab[oo + 1];
            tab[no + 2] = kk;
            tab[no + 3] = oldTab[oo + 3];
            distinct[nd++] = ni;
          }
        }
        break;
      }
      if (tab[o + 2] === h && tab[o + 3] === pk) {
        if (len < 4) { tab[o + 1]++; break; }
        const s2 = st - 1;
        if (len === 4) {
          const c2 = buf[s2 + 4];
          if (c2 < 97 || c2 > 122) { tab[o + 1]++; break; }
        } else {
          let k = 4;
          while (k < len && buf[s + k] === buf[s2 + k]) k++;
          if (k === len) {
            const c2 = buf[s2 + len];
            if (c2 < 97 || c2 > 122) { tab[o + 1]++; break; }
          }
        }
      }
      idx = (idx + 1) & mask;
    }
  }

  // Lexicographic compare of two slots: packed prefix first, then bytes.
  function lexCmp(o1, o2) {
    const p1 = tab[o1 + 3], p2 = tab[o2 + 3];
    if (p1 !== p2) return (p1 >>> 0) < (p2 >>> 0) ? -1 : 1;
    let s1 = tab[o1] - 1, s2 = tab[o2] - 1;
    let k = 4;
    for (;;) {
      const c1 = buf[s1 + k], c2 = buf[s2 + k];
      const l1 = c1 >= 97 && c1 <= 122, l2 = c2 >= 97 && c2 <= 122;
      if (!l1 || !l2) return l1 ? 1 : l2 ? -1 : 0;
      if (c1 !== c2) return c1 - c2;
      k++;
    }
  }

  // Keep the best ten slots, sorted by count descending, word ascending.
  // The 10th place's count and packed prefix are cached, so rejecting a
  // candidate (the common case when tens of thousands of words tie) is
  // usually two integer compares with no function call.
  const top = new Int32Array(10);
  let nt = 0;
  let threshCount = -1;
  let threshPack = 0;
  for (let d = 0; d < nd; d++) {
    const o = distinct[d] << 2;
    const c = tab[o + 1];
    if (nt === 10) {
      if (c < threshCount) continue;
      if (c === threshCount) {
        const pk = tab[o + 3];
        if (pk !== threshPack) {
          if ((pk >>> 0) > (threshPack >>> 0)) continue;
        } else if (lexCmp(o, top[9]) > 0) continue;
      }
    }
    let j = nt < 10 ? nt : 9;
    while (j > 0) {
      const po = top[j - 1];
      const pc = tab[po + 1];
      if (pc > c) break;
      if (pc === c && lexCmp(po, o) < 0) break;
      if (j < 10) top[j] = po;
      j--;
    }
    top[j] = o;
    if (nt < 10) nt++;
    if (nt === 10) {
      threshCount = tab[top[9] + 1];
      threshPack = tab[top[9] + 3];
    }
  }

  let out = '';
  for (let j = 0; j < nt; j++) {
    const o = top[j];
    const st = tab[o] - 1;
    let e = st;
    while (e < n && buf[e] >= 97 && buf[e] <= 122) e++;
    out += buf.toString('latin1', st, e) + ' ' + tab[o + 1] + '\n';
  }
  return out;
}

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
let names = null;
try { names = fs.readdirSync(inDir); } catch { names = null; }
if (names && names.length > 0) {
  const name = names.find((x) => x.endsWith('.in')) || names[0];
  const buf = fs.readFileSync(inDir + '/' + name);
  const outName = name.endsWith('.in') ? name.slice(0, -3) + '.out' : name + '.out';
  fs.writeFileSync(outDir + '/' + outName, solve(buf));
} else {
  // Local sample check: no input directory, so read stdin and write stdout.
  process.stdout.write(solve(fs.readFileSync(0)));
}

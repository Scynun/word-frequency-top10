// Top-10 word frequency, fastest CPU time.
// Single pass over the raw bytes with a custom open-addressing hash table:
// no string allocation per word, exact byte comparison on every hash hit
// (so crafted hash collisions cannot merge distinct words), and the first
// four bytes of each distinct word packed into one integer so short-word
// equality and lexicographic tie-breaks usually resolve in one compare.
import fs from 'node:fs';

const imul = Math.imul;

function solve(buf) {
  const n = buf.length;
  let size = 1024;
  while (size < 131072 && size * 6 < n) size <<= 1;
  let mask = size - 1;
  // Slot layout, interleaved: [start + 1, length, count, hash]
  let tab = new Int32Array(size * 4);
  let pack = new Int32Array(size);
  // Distinct-slot list starts small (most tests have far fewer distinct
  // words than table slots) and doubles on demand, so a run does not pay
  // to zero a full-size array it will barely use.
  let distinct = new Int32Array(Math.min(size, 32768));
  let nd = 0;

  let i = 0;
  while (i < n) {
    let c = buf[i];
    if (c < 97 || c > 122) { i++; continue; }
    const s = i;
    let h = 2166136261 | 0;
    while (i < n) {
      c = buf[i];
      if (c < 97 || c > 122) break;
      h = imul(h ^ c, 16777619);
      i++;
    }
    const len = i - s;
    let pk = buf[s] << 24;
    if (len > 1) pk |= buf[s + 1] << 16;
    if (len > 2) pk |= buf[s + 2] << 8;
    if (len > 3) pk |= buf[s + 3];

    let idx = h & mask;
    for (;;) {
      const o = idx << 2;
      const st = tab[o];
      if (st === 0) {
        tab[o] = s + 1;
        tab[o + 1] = len;
        tab[o + 2] = 1;
        tab[o + 3] = h;
        pack[idx] = pk;
        if (nd === distinct.length) {
          const grown = new Int32Array(distinct.length * 2);
          grown.set(distinct);
          distinct = grown;
        }
        distinct[nd++] = idx;
        if (nd * 10 > size * 7) {
          // Grow and rehash before the table gets crowded.
          const oldTab = tab, oldPack = pack, oldDistinct = distinct, oldNd = nd;
          size <<= 1;
          mask = size - 1;
          tab = new Int32Array(size * 4);
          pack = new Int32Array(size);
          distinct = new Int32Array(Math.max(32768, oldNd * 2));
          nd = 0;
          for (let d = 0; d < oldNd; d++) {
            const oo = oldDistinct[d] << 2;
            let ni = oldTab[oo + 3] & mask;
            while (tab[ni << 2] !== 0) ni = (ni + 1) & mask;
            const no = ni << 2;
            tab[no] = oldTab[oo];
            tab[no + 1] = oldTab[oo + 1];
            tab[no + 2] = oldTab[oo + 2];
            tab[no + 3] = oldTab[oo + 3];
            pack[ni] = oldPack[oldDistinct[d]];
            distinct[nd++] = ni;
          }
        }
        break;
      }
      if (tab[o + 3] === h && tab[o + 1] === len && pack[idx] === pk) {
        if (len <= 4) { tab[o + 2]++; break; }
        const s2 = st - 1;
        let k = 4;
        while (k < len && buf[s + k] === buf[s2 + k]) k++;
        if (k === len) { tab[o + 2]++; break; }
      }
      idx = (idx + 1) & mask;
    }
  }

  // Lexicographic compare of two slots: packed prefix first, then bytes.
  function lexCmp(o1, o2) {
    const p1 = pack[o1 >> 2], p2 = pack[o2 >> 2];
    if (p1 !== p2) return (p1 >>> 0) < (p2 >>> 0) ? -1 : 1;
    const l1 = tab[o1 + 1], l2 = tab[o2 + 1];
    if (l1 <= 4 && l2 <= 4) return l1 - l2;
    const s1 = tab[o1] - 1, s2 = tab[o2] - 1;
    const m = l1 < l2 ? l1 : l2;
    for (let k = 4; k < m; k++) {
      const d = buf[s1 + k] - buf[s2 + k];
      if (d !== 0) return d;
    }
    return l1 - l2;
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
    const c = tab[o + 2];
    if (nt === 10) {
      if (c < threshCount) continue;
      if (c === threshCount) {
        const pk = pack[distinct[d]];
        if (pk !== threshPack) {
          if ((pk >>> 0) > (threshPack >>> 0)) continue;
        } else if (lexCmp(o, top[9]) > 0) continue;
      }
    }
    let j = nt < 10 ? nt : 9;
    while (j > 0) {
      const po = top[j - 1];
      const pc = tab[po + 2];
      if (pc > c) break;
      if (pc === c && lexCmp(po, o) < 0) break;
      if (j < 10) top[j] = po;
      j--;
    }
    top[j] = o;
    if (nt < 10) nt++;
    if (nt === 10) {
      threshCount = tab[top[9] + 2];
      threshPack = pack[top[9] >> 2];
    }
  }

  let out = '';
  for (let j = 0; j < nt; j++) {
    const o = top[j];
    out += buf.toString('latin1', tab[o] - 1, tab[o] - 1 + tab[o + 1]) + ' ' + tab[o + 2] + '\n';
  }
  return out;
}

let names = null;
try { names = fs.readdirSync('/input'); } catch { names = null; }
if (names && names.length > 0) {
  const name = names.find((x) => x.endsWith('.in')) || names[0];
  const buf = fs.readFileSync('/input/' + name);
  const outName = name.endsWith('.in') ? name.slice(0, -3) + '.out' : name + '.out';
  fs.writeFileSync('/output/' + outName, solve(buf));
} else {
  // Local sample check: no /input directory, so read stdin and write stdout.
  process.stdout.write(solve(fs.readFileSync(0)));
}

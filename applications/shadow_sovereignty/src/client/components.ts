/** The connected piece of a territory that contains a cell (an island or exclave), by flood fill on the ownership grid. The date line is crossed. */

export function floodPart(owners: ArrayLike<number>, w: number, h: number, start: number): Int32Array {
  const owner = owners[start] as number;
  const seen = new Uint8Array(w * h), queue = new Int32Array(w * h);
  let head = 0, tail = 0;
  queue[tail++] = start;
  seen[start] = 1;
  while (head < tail) {
    const i = queue[head++] as number, x = i % w, y = (i - x) / w;
    const next = [y * w + (x + 1 === w ? 0 : x + 1), y * w + (x === 0 ? w - 1 : x - 1), y > 0 ? i - w : -1, y < h - 1 ? i + w : -1];
    for (const n of next) {
      if (n >= 0 && !seen[n] && owners[n] === owner) { seen[n] = 1; queue[tail++] = n; }
    }
  }
  return queue.slice(0, tail);
}

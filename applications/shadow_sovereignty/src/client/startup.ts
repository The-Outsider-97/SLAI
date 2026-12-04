/** What the shared start-up screen (``tools/web/startup/loader.js``, the same one SPADRA and SLAI Writer use) is told while the atlas starts: the real stage
 *  and how far along it is. It listens for ``slai:startup-update`` {message, progress 0..1}, ``slai:ready`` and ``slai:startup-error``. */

export type Report = (message: string, progress: number) => void;

/** Tell the start-up screen the current stage. Nothing listens once the screen is gone. */
export const report: Report = (message, progress) => { window.dispatchEvent(new CustomEvent("slai:startup-update", { detail: { message, progress } })); };

/** The stages, as the share of the bar each one ends at. Loading the pieces of the world fills the span between ``world`` and ``loaded``. */
export const STAGE = { agent: 0.08, world: 0.15, loaded: 0.6, atlas: 0.7, pictures: 0.75, done: 1 } as const;

/** Progress while ``done`` of ``total`` pieces of the world have arrived. */
export const worldProgress = (done: number, total: number): number => STAGE.world + (STAGE.loaded - STAGE.world) * Math.min(1, Math.max(0, total > 0 ? done / total : 0));

/** Wait for the map pictures, but never longer than ``limitMs``: a slow connection must not hold the atlas back once it is usable. ``true`` when they loaded. */
export async function picturesOrTimeout(pictures: Promise<void>, limitMs: number): Promise<boolean> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<boolean>((resolve) => { timer = setTimeout(() => resolve(false), limitMs); });
  try { return await Promise.race([pictures.then(() => true), late]); } finally { clearTimeout(timer); }
}

export const finished = (): void => { window.dispatchEvent(new Event("slai:ready")); };
export const failed = (message: string): void => { window.dispatchEvent(new CustomEvent("slai:startup-error", { detail: message })); };

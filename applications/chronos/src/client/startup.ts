/** What the shared start-up screen (``tools/web/startup/loader.js``) is told while Chronos starts: the real stage and how far along it is. */
export type Report = (message: string, progress: number) => void;
export const report: Report = (message, progress) => { window.dispatchEvent(new CustomEvent("slai:startup-update", { detail: { message, progress } })); };
export const STAGE = { server: 0.15, slai: 0.45, game: 0.75, done: 1 } as const;
export const finished = (): void => { window.dispatchEvent(new Event("slai:ready")); };
export const failed = (message: string): void => { window.dispatchEvent(new CustomEvent("slai:startup-error", { detail: message })); };

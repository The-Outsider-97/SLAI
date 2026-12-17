/** What the shared start-up screen (``tools/web/startup/loader.js``) is told while Aether starts: the real stage and how far along it is. */
export const report = (message: string, progress: number): void => { window.dispatchEvent(new CustomEvent("slai:startup-update", { detail: { message, progress } })); };
export const STAGE = { server: 0.2, board: 0.7, done: 1 } as const;
export const finished = (): void => { window.dispatchEvent(new Event("slai:ready")); };
export const failed = (message: string): void => { window.dispatchEvent(new CustomEvent("slai:startup-error", { detail: message })); };

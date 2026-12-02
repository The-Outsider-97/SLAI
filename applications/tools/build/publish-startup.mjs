import { cpSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const SOURCE = new URL('../web/startup/', import.meta.url);

/** Copy the shared start-up screen (loader.js and loader.css) to ``<target>/startup``. */
export function copyStartup(target) {
  cpSync(SOURCE, join(target, 'startup'), { recursive: true });
}

export function publishStartup(dist) {
  if (readFileSync(join(dist, 'index.html'), 'utf8').includes('startup/loader.js')) copyStartup(dist);
}

// ``node publish-startup.mjs <folder>`` puts the shared start-up screen into a folder that is not a build output, for example a desktop shell's splash page.
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  if (!process.argv[2]) { console.error('usage: node publish-startup.mjs <folder>'); process.exit(2); }
  copyStartup(resolve(process.argv[2]));
}

/** The one Node API these tests use beyond the shared shims (``applications/tools/typings``): reading the recorded games. */
declare module "node:fs" {
  export function readFileSync(path: URL | string, encoding: "utf8"): string;
}

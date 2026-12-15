/** The 3D models as the server sends them (``model3d.py`` flattens the ``.sgeo`` files): triangles per material in units of one tile, +Z up, the board centred on the
 *  origin with row 0 at +Y and column 0 at -X, pieces standing on their own origin and facing +Y. */

export type BoardStyle = "dark" | "rulebook";
export const BOARD_STYLES: Array<{ key: BoardStyle; label: string }> = [{ key: "dark", label: "Dark" }, { key: "rulebook", label: "Rulebook" }];

export interface Material { color: number[]; emissive: number[]; roughness: number; metallic: number }
export interface MeshPart { material: string; positions: number[]; normals: number[]; indices: number[] }
export interface TileInfo { name: string; row: number; col: number; class: "field" | "home" | "core" | "centre" }

export interface BoardPack {
  format: string; kind: "board"; style: BoardStyle; size: number; source: "file" | "built"; unit: "tile"; pitch: number;
  surfaceZ: number; frame: number; materials: Record<string, Material>; parts: MeshPart[]; tiles: TileInfo[];
}
export interface PiecesPack {
  format: string; kind: "pieces"; style: BoardStyle; source: "file" | "built"; unit: "tile"; pitch: number; radius: number; height: number;
  materials: Record<string, Material>; pieces: Record<string, { parts: MeshPart[]; top: number }>;
}
export interface ModelsInfo { styles: Array<{ key: BoardStyle; label: string }>; sizes: number[]; available: boolean; directory: string }

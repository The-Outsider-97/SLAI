/** Background music, the sound a slide arrives with, and the sound of an effect. */
import { h, queryString, replace } from "./kit.js";
import type { Editor, Sound, State, Track } from "./types.js";

export interface SoundName { name: string; label: string }
const $ = <T extends HTMLElement = HTMLInputElement>(id: string): T => document.getElementById(id) as unknown as T;

export function sounds(editor: Editor) {
  let builtins: SoundName[] = [];
  let audio: HTMLAudioElement | null = null;
  let picking: ((file: File) => void) | null = null;
  const file = h("input", { type: "file", id: "soundFile", accept: ".mp3,.wav,.ogg,.m4a,audio/*", hidden: true });
  document.body.append(file);
  file.onchange = () => {
    const picked = file.files?.[0];
    file.value = "";
    if (picked) picking?.(picked);
  };

  function stop(): void {
    audio?.pause();
    audio = null;
    $("musicPlay").textContent = "Play";
  }
  function play(asset: string, volume: number): void {
    stop();
    audio = new Audio(editor.asset("/media/" + asset));
    audio.volume = volume;
    audio.onended = stop;
    void audio.play().catch(() => editor.message("This sound could not be played.", true));
  }

  /** Put a built-in sound (by name) or a file on the target, as one step. */
  async function attach(target: "music" | "transition" | "effect", what: { builtin: string } | File, track?: string): Promise<void> {
    await editor.edit();
    await editor.enqueue(async () => {
      const slide = editor.model.slide.id;
      const query = { ...editor.version(), slide, target, track, ...(what instanceof File ? { name: what.name } : what) };
      editor.render(await editor.api.upload<State>("/sound" + queryString(query), what instanceof File ? what : new Blob([])));
      editor.message("Sound added");
    });
  }
  function choose(then: (file: File) => void): void {
    picking = then;
    file.click();
  }

  /** The names offered wherever a sound is chosen; a sound already in the deck is listed under its own name. */
  function options(current: Sound | undefined): HTMLOptionElement[] {
    const name = current ? (editor.model.sounds[current.asset_id] ?? "Sound").replace(/\.[a-z0-9]+$/i, "") : "";
    return [
      new Option("No sound", ""),
      ...(current ? [new Option("♪ " + name, "current", true, true)] : []),
      ...builtins.map((b) => new Option(b.label, b.name)),
      new Option("From a file…", "file"),
    ];
  }

  /** The sound chooser on one effect in the sequence. */
  function forEffect(track: Track): HTMLElement {
    const select = h("select", { attrs: { "aria-label": "Sound for this effect" } }, ...options(track.sound));
    select.value = track.sound ? "current" : "";
    select.onchange = () => {
      const value = select.value;
      if (value === "") void editor.edit([{ op: "set_effect_sound", slide_id: editor.model.slide.id, track_id: track.id, sound: null }]);
      else if (value === "file") {
        select.value = track.sound ? "current" : "";
        choose((picked) => void attach("effect", picked, track.id));
      } else if (value !== "current") {
        void attach("effect", { builtin: value }, track.id);
        const preview = new Audio(editor.asset("/sounds/" + value));
        void preview.play().catch(() => {});
      }
    };
    return h("label", { class: "track-sound" }, h("span", { text: "Sound" }), select);
  }

  function render(): void {
    const { music, slide } = editor.model;
    $("musicName").textContent = music ? (editor.model.sounds[music.asset_id] ?? "Music") : "None";
    for (const id of ["removeMusic", "musicPlay", "musicVolume", "musicLoop"]) $<HTMLInputElement>(id).disabled = !music;
    $("musicVolume").value = String(Math.round((music?.volume ?? 0.6) * 100));
    $("musicLoop").checked = music?.loop ?? true;
    const sound = slide.transition.sound;
    const select = $<HTMLSelectElement>("slideSound");
    replace(select, ...options(sound));
    select.value = sound ? "current" : "";
    $<HTMLButtonElement>("slideSoundPlay").disabled = !sound;
  }

  const setMusic = (changes: Record<string, unknown> | null) =>
    editor.edit([{ op: "set_music", music: changes && { ...editor.model.music, ...changes } }]);

  function setUp(catalog: SoundName[]): void {
    builtins = catalog;
    $("chooseMusic").onclick = () => choose((picked) => void attach("music", picked));
    $("removeMusic").onclick = () => { stop(); void setMusic(null); };
    $("musicPlay").onclick = () => {
      const music = editor.model.music;
      if (!music) return;
      if (audio) return stop();
      play(music.asset_id, music.volume);
      $("musicPlay").textContent = "Stop";
    };
    $("musicVolume").onchange = () => {
      const volume = Number($("musicVolume").value) / 100;
      if (audio) audio.volume = volume;
      void setMusic({ volume });
    };
    $("musicLoop").onchange = () => void setMusic({ loop: $("musicLoop").checked });
    const select = $<HTMLSelectElement>("slideSound");
    select.onchange = () => {
      const value = select.value, slide = editor.model.slide, plain = { ...slide.transition };
      delete plain.sound;
      if (value === "") void editor.edit([{ op: "set_transition", slide_id: slide.id, transition: plain }]);
      else if (value === "file") {
        select.value = slide.transition.sound ? "current" : "";
        choose((picked) => void attach("transition", picked));
      } else if (value !== "current") {
        void attach("transition", { builtin: value });
        void new Audio(editor.asset("/sounds/" + value)).play().catch(() => {});
      }
    };
    $("slideSoundPlay").onclick = () => {
      const sound = editor.model.slide.transition.sound;
      if (sound) play(sound.asset_id, sound.volume);
    };
  }
  return { setUp, render, forEffect, stop };
}

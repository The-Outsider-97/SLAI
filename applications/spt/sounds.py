"""The sound effects SPT comes with. They are synthesised here, so there are no recordings to ship or license.

A chosen effect is copied into the deck like any other sound, which keeps the .spt file self-contained.
"""

import io
import wave
from array import array
from functools import lru_cache
from math import exp, pi, sin
from random import Random

RATE = 22050


def _render(seconds, sample):
    """`sample(t, noise)` returns -1..1; the last few milliseconds are faded so nothing clicks."""
    noise = Random(7)
    count = int(RATE * seconds)
    tail = int(RATE * 0.008)
    data = array(
        "h",
        (
            int(32000 * max(-1.0, min(1.0, sample(i / RATE, noise))) * min(1.0, (count - i) / tail))
            for i in range(count)
        ),
    )
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(data.tobytes())
    return out.getvalue()


def _bell(t, pitch, start=0.0, decay=5.0):
    if t < start:
        return 0.0
    age = t - start
    tone = sin(2 * pi * pitch * age) + 0.35 * sin(2 * pi * pitch * 2.76 * age)
    return 0.5 * tone * exp(-decay * age) * min(1.0, age / 0.004)


def _click(t, noise):
    return (0.6 * sin(2 * pi * 1800 * t) + 0.3 * noise.uniform(-1, 1)) * exp(-180 * t)


def _pop(t, _noise):
    return 0.8 * sin(2 * pi * (320 * t + 2600 * t * t)) * exp(-28 * t)


def _chime(t, _noise):
    return 0.6 * (_bell(t, 659.25) + _bell(t, 830.61, 0.14) + _bell(t, 987.77, 0.28))


def _ding(t, _noise):
    return 0.9 * _bell(t, 1318.5, decay=4.0)


def _drum(t, noise):
    body = sin(2 * pi * (150 * t - 160 * t * t)) * exp(-9 * t)
    return 0.85 * body + 0.25 * noise.uniform(-1, 1) * exp(-60 * t)


def _whoosh():
    smooth = [0.0]

    def sample(t, noise):
        swell = sin(pi * min(1.0, t / 0.6))
        smooth[0] += (0.03 + 0.35 * swell * swell) * (noise.uniform(-1, 1) - smooth[0])
        return 1.6 * smooth[0] * swell

    return sample


def _rise(t, _noise):
    return 0.45 * sin(2 * pi * (240 * t + 500 * t * t)) * sin(pi * min(1.0, t / 0.7))


def _applause():
    claps = Random(11)
    starts = sorted((claps.uniform(0, 2.2), claps.uniform(0.25, 1.0)) for _ in range(260))
    live, at = [], [0]

    def sample(t, noise):
        while at[0] < len(starts) and starts[at[0]][0] <= t:
            live.append(starts[at[0]])
            at[0] += 1
        while live and t - live[0][0] > 0.03:
            live.pop(0)
        level = sum(loud * exp(-(t - start) * 190) for start, loud in live)
        return 0.28 * level * noise.uniform(-1, 1) * min(1.0, t / 0.3, max(0.0, (2.4 - t) / 0.6))

    return sample


# name: (label, seconds, a function making the sample function)
_LIBRARY = {
    "click": ("Click", 0.06, lambda: _click),
    "pop": ("Pop", 0.16, lambda: _pop),
    "ding": ("Ding", 0.9, lambda: _ding),
    "chime": ("Chime", 1.2, lambda: _chime),
    "whoosh": ("Whoosh", 0.6, _whoosh),
    "rise": ("Rise", 0.7, lambda: _rise),
    "drum": ("Drum", 0.4, lambda: _drum),
    "applause": ("Applause", 2.4, _applause),
}


def catalog():
    return [{"name": name, "label": label} for name, (label, _, _) in _LIBRARY.items()]


@lru_cache(maxsize=None)
def builtin(name):
    """`(file name, WAV bytes)`; raises KeyError for a name SPT does not have."""
    label, seconds, make = _LIBRARY[name]
    return label + ".wav", _render(seconds, make())

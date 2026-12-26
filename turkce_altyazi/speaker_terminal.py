"""TTY'de son altyazıları yerinde çiz; yönlendirmede kimlikli JSON olayları yaz."""

import json
import os
import shutil
import sys
import textwrap


class SpeakerTerminal:
    def __init__(self):
        self.tty = sys.stdout.isatty()
        if self.tty and os.name == "nt":
            import ctypes
            handle = ctypes.windll.kernel32.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            self.tty = bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)) and
                            ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 4))
        self.lines = 0
        self.ledger = None
        self.status = "Mikrofon açık; Ctrl+C ile durdur."
        self.last_temporary = None

    def notify(self, kind, row):
        if not self.tty:
            if kind == "clear":
                return
            if kind == "temporary":
                signature = row.id, row.text, row.labels
                if signature == self.last_temporary:
                    return
                self.last_temporary = signature
            event = dict(event=kind, id=row.id, speakers=row.labels, **row.metrics())
            if kind in ("final", "temporary"):
                event["text"] = row.text
            print(json.dumps(event, ensure_ascii=False), flush=True)
        else:
            self.draw()

    def draw(self):
        if not self.tty or self.ledger is None:
            return
        columns, height = shutil.get_terminal_size((100, 30))
        width = max(20, columns-1)
        content = [self.status]
        rows = list(self.ledger.rows)[-8:] + ([self.ledger.pending] if self.ledger.pending else [])
        for row in rows:
            state = "kesin" if row.finalized_at is not None else "geçici"
            pieces = []
            previous = None
            for word, label in zip(row.words, row.labels):
                if label != previous:
                    pieces.append(f"{label}:")
                    previous = label
                pieces.append("".join(c for c in word.text.strip() if c.isprintable()))
            metrics = row.metrics()
            def value(key):
                val = metrics[key]
                return "bekliyor" if val is None else f"{val:.2f}s"
            content.append(f"#{row.id} [{state}] " + " ".join(pieces))
            content.append(f"  Δilk={value('first_latency')} Δkesin={value('final_latency')} "
                           f"Δkonuşmacı={value('speaker_latency')}")
        heading = textwrap.wrap(content[0], width=width) or [""]
        body = [part for line in content[1:] for part in (textwrap.wrap(line, width=width) or [""])]
        wrapped = heading + body[-max(1, height-len(heading)-2):]
        if self.lines:
            print(f"\033[{self.lines}A", end="")
        print("\r\033[J" + "\n".join(wrapped), flush=True)
        self.lines = len(wrapped)

    def set_status(self, status):
        if status != self.status:
            self.status = status
            if self.tty:
                self.draw()
            else:
                print(json.dumps(dict(event="status", message=status), ensure_ascii=False), flush=True)

"""Altyazı kimlikleri ve gecikmiş konuşmacı bilgisinin yerinde güncellenmesi."""

from collections import deque
from dataclasses import dataclass, field

from .diarization import DiarizationError, Turn, UNKNOWN, match_speaker


class SpeakerTimeline:
    def __init__(self):
        self.turns = []
        self.coverage = deque()
        self.labels = {}
        self.watermark = 0.0

    def update(self, event):
        ready = event["ready_at"]
        for start, end, cluster in sorted(event["turns"]):
            if cluster not in self.labels:
                self.labels[cluster] = f"Kişi {len(self.labels)+1}"
            self.turns.append((Turn(start, end, cluster), ready))
        self.watermark = event["covered_until"]
        self.coverage.append((self.watermark, ready))

    def assign(self, start, end):
        if end > self.watermark + 1e-6:
            return UNKNOWN, None
        relevant = [(turn, ready) for turn, ready in self.turns if turn.start < end and turn.end > start]
        label = match_speaker(start, end, [turn for turn, _ in relevant], self.labels)
        if label == UNKNOWN:
            return label, None
        coverage_time = next((ready for until, ready in self.coverage if until >= end - 1e-6), None)
        if coverage_time is None:
            return UNKNOWN, None
        available = max([coverage_time] + [ready for turn, ready in relevant if self.labels[turn.speaker] == label])
        return label, available

    def prune(self, before):
        self.turns = [(turn, ready) for turn, ready in self.turns if turn.end >= before]
        while len(self.coverage) > 1 and self.coverage[1][0] < before:
            self.coverage.popleft()


@dataclass
class CaptionRow:
    id: int
    words: list
    finalized_at: float | None = None
    labels: list = field(default_factory=list)
    speaker_times: list = field(default_factory=list)
    frozen: bool = False

    @property
    def text(self):
        return " ".join(w.text.strip() for w in self.words)

    def metrics(self):
        end = self.words[-1].end
        first = max(w.first_seen for w in self.words)
        ready = max(self.speaker_times) if self.speaker_times and all(t is not None for t in self.speaker_times) else None
        return dict(first_at=first, finalized_at=self.finalized_at, speaker_ready_at=ready,
                    first_latency=max(0, first-end),
                    final_latency=None if self.finalized_at is None else max(0, self.finalized_at-end),
                    speaker_latency=None if ready is None else max(0, ready-end))


class CaptionLedger:
    def __init__(self, notify, max_rows=100):
        self.timeline = SpeakerTimeline()
        self.notify = notify
        self.rows = deque()
        self.pending = None
        self.next_id = 1
        self.max_rows = max_rows

    def assign(self, row):
        assignments = [self.timeline.assign(w.start, w.end) for w in row.words]
        row.labels = [label for label, _ in assignments]
        row.speaker_times = [ready for _, ready in assignments]

    def __call__(self, kind, words, now):
        if not words:
            if kind == "temporary" and self.pending is not None:
                self.pending = None
                self.notify("clear", None)
            return
        row = CaptionRow(self.next_id, list(words), now if kind == "final" else None)
        self.assign(row)
        if kind == "final":
            if len(self.rows) >= self.max_rows:
                removed = self.rows.popleft()
                if UNKNOWN in removed.labels:
                    self.notify("expired", removed)
            self.rows.append(row)
            self.pending = None
            self.next_id += 1
        else:
            self.pending = row
        self.notify(kind, row)
        self.prune()

    def update(self, event):
        self.timeline.update(event)
        for row in list(self.rows) + ([self.pending] if self.pending else []):
            if row.frozen:
                continue
            if row.words[-1].end < self.timeline.watermark - 120:
                row.frozen = True
                if UNKNOWN in row.labels:
                    self.notify("expired", row)
                continue
            before = row.labels[:], row.speaker_times[:]
            self.assign(row)
            if (row.labels, row.speaker_times) != before:
                self.notify("label_update", row)
        self.prune()

    def prune(self):
        retained = list(self.rows) + ([self.pending] if self.pending else [])
        before = min((row.words[0].start for row in retained if not row.frozen), default=max(0, self.timeline.watermark-120))
        self.timeline.prune(max(0, before-1, self.timeline.watermark-120))
        if len(self.timeline.turns) > 10000:
            raise DiarizationError("Diart zaman çizelgesi kapasitesi aşıldı; oturum durduruldu.")

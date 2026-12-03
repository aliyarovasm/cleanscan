"""Person tracker: gives each person a stable ID across frames.

ByteTrack-style, kept small and dependency-free:

1. Duplicate boxes for the same person are removed.
2. Confident detections are matched to existing tracks by IoU.
3. Low-confidence detections (e.g. a partly hidden person) are used only to
   continue existing tracks, never to start new ones.
4. A confident detection that matches nothing is first compared with
   recently lost tracks (similar size, nearby) before it gets a new ID.
5. New tracks are only reported after `min_hits` frames, which filters out
   one-frame false detections.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from cleanscan_edge.types import Box, Detection


def iou(a: Box, b: Box) -> float:
    inter = _intersection(a, b)
    if inter == 0:
        return 0.0
    return inter / (_area(a) + _area(b) - inter)


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def remove_duplicates(
    dets: list[Detection], iou_max: float = 0.6, contain_max: float = 0.7
) -> list[Detection]:
    """Drop a box that overlaps, or sits mostly inside, a more confident box."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: d.confidence, reverse=True):
        dup = any(
            iou(d.box, k.box) > iou_max or _intersection(d.box, k.box) > contain_max * _area(d.box)
            for k in kept
        )
        if not dup:
            kept.append(d)
    return kept


@dataclass(slots=True)
class _Track:
    id: int
    box: Box
    hits: int = 1
    missed: int = 0
    reported: bool = False


class IoUTracker:
    def __init__(
        self,
        high: float = 0.5,
        iou_threshold: float = 0.2,
        low_iou_threshold: float = 0.3,
        max_missed: int = 15,
        min_hits: int = 3,
        rejoin_distance: float = 0.6,
    ) -> None:
        self.high = high
        self.iou_threshold = iou_threshold
        self.low_iou_threshold = low_iou_threshold
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.rejoin_distance = rejoin_distance
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        dets = remove_duplicates(detections)
        high = [d for d in dets if d.confidence >= self.high]
        low = [d for d in dets if d.confidence < self.high]

        assigned: dict[int, _Track] = {}  # index into `dets` -> track
        free = list(self._tracks)
        for di, track in self._match(high, free, self.iou_threshold):
            assigned[dets.index(high[di])] = track
            free.remove(track)
        # Low-confidence boxes may only continue people we are already sure about.
        confirmed = [t for t in free if t.reported]
        for di, track in self._match(low, confirmed, self.low_iou_threshold):
            assigned[dets.index(low[di])] = track
            free.remove(track)

        # Unmatched confident detections: rejoin a lost track or start a new one.
        for det in high:
            di = dets.index(det)
            if di in assigned:
                continue
            lost = [t for t in free if t.missed > 0 and self._close(t.box, det.box)]
            if lost:
                track = min(lost, key=lambda t: _centre_distance(t.box, det.box))
                free.remove(track)
            else:
                track = _Track(id=0, box=det.box, hits=0)
                self._tracks.append(track)
            assigned[di] = track

        out = []
        for di, track in assigned.items():
            det = dets[di]
            track.box, track.missed = det.box, 0
            track.hits += 1
            if track.hits >= self.min_hits or track.reported:
                if track.id == 0:
                    track.id, self._next_id = self._next_id, self._next_id + 1
                track.reported = True
                out.append(replace(det, track_id=track.id))

        for track in free:
            track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]
        return sorted(out, key=lambda d: d.track_id)

    @staticmethod
    def _match(dets: list[Detection], tracks: list[_Track], threshold: float) -> list[tuple[int, _Track]]:
        pairs = sorted(
            ((iou(t.box, d.box), di, ti) for ti, t in enumerate(tracks) for di, d in enumerate(dets)),
            reverse=True,
        )
        used_d, used_t, out = set(), set(), []
        for score, di, ti in pairs:
            if score < threshold:
                break
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            out.append((di, tracks[ti]))
        return out

    def _close(self, a: Box, b: Box) -> bool:
        wa, wb = a[2] - a[0], b[2] - b[0]
        ha, hb = a[3] - a[1], b[3] - b[1]
        similar = 0.6 <= (wb * hb) / max(1.0, wa * ha) <= 1.6
        return similar and _centre_distance(a, b) <= self.rejoin_distance * max(wa, wb)


def _centre_distance(a: Box, b: Box) -> float:
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

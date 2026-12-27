"""Kısa geometrik izler ve RAM'de tutulan oturum içi görsel kişi kimlikleri."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FaceDetection:
    box: tuple[float, float, float, float]  # normalized x1,y1,x2,y2
    mouth: tuple[tuple[float, float], ...]

    def __post_init__(self):
        x1, y1, x2, y2 = self.box
        values = (*self.box, *(v for point in self.mouth for v in point))
        if (not all(math.isfinite(v) and 0 <= v <= 1 for v in values)
                or not x1 < x2 or not y1 < y2 or len(self.mouth) < 3):
            raise ValueError("Geçersiz normalize yüz/ağız koordinatları.")


@dataclass(frozen=True)
class TrackedFace:
    track_id: int | None
    detection: FaceDetection
    state: str  # new, tracked, reacquired, ambiguous
    candidate_id: int | None = None  # geometry-only hint, never an assigned person


@dataclass(frozen=True)
class FrameTracks:
    frame_index: int
    captured_at_ns: int  # monotonic clock, frame receipt, not exposure time
    faces: tuple[TrackedFace, ...]
    missing_ids: tuple[int, ...]
    expired_ids: tuple[int, ...]
    dormant_ids: tuple[int, ...] = ()

    @property
    def visible_count(self):
        return len(self.faces)


def center(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection / union if union else 0.0


@dataclass
class _Track:
    id: int
    detection: FaceDetection
    seen_ns: int
    velocity: tuple[float, float] = (0.0, 0.0)
    missing: bool = False

    def cost(self, detection, now):
        age = min(.25,(now-self.seen_ns)/1e9)
        dx, dy = (v*age for v in self.velocity)
        a = self.detection.box
        predicted = (a[0]+dx, a[1]+dy, a[2]+dx, a[3]+dy)
        b = detection.box
        area_ratio = (b[2]-b[0])*(b[3]-b[1])/((a[2]-a[0])*(a[3]-a[1]))
        distance = math.dist(center(predicted), center(b)) / max(a[2]-a[0],a[3]-a[1])
        if not .2 <= area_ratio <= 5 or distance > 1.5:
            return None
        return .65*distance + .35*(1-iou(predicted,b))

    def update(self, detection, now):
        elapsed = (now-self.seen_ns)/1e9
        before, after = center(self.detection.box), center(detection.box)
        # Ölçülen hareketi yumuşat; bu, kişiye ait bir görünüş/kimlik modeli değildir.
        self.velocity = tuple(.6*(new-old)/elapsed+.4*v for old,new,v in zip(before,after,self.velocity))
        self.detection, self.seen_ns, self.missing = detection, now, False


class _MotionTracker:
    """Mutual-best motion/IoU matching; close alternatives stay unassigned.

    Keep missing tracks for <1 second. Expired IDs are never reused.
    At most four detections and sixteen retained tracks bound session memory.
    """

    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.last_ns = None
        self.frame_index = 0

    def update(self, detections, captured_at_ns):
        if type(captured_at_ns) is not int or captured_at_ns < 0 or (self.last_ns is not None and captured_at_ns <= self.last_ns):
            raise ValueError("Kare zaman damgaları monoton ve artan olmalıdır.")
        if len(detections) > 4:
            raise ValueError("Bir karede en fazla dört yüz desteklenir.")
        self.last_ns = captured_at_ns
        expired = sorted(id for id,t in self.tracks.items() if captured_at_ns-t.seen_ns >= 1_000_000_000)
        for id in expired:
            del self.tracks[id]
        costs = {}
        for id,track in self.tracks.items():
            for index,detection in enumerate(detections):
                cost = track.cost(detection,captured_at_ns)
                if cost is not None and cost <= .9:
                    costs[id,index] = cost
        by_track = {id: sorted((c,index) for (tid,index),c in costs.items() if tid==id) for id in self.tracks}
        by_detection = {index: sorted((c,id) for (id,j),c in costs.items() if j==index) for index in range(len(detections))}
        matches = {}
        for id, options in by_track.items():
            if not options:
                continue
            cost,index = options[0]
            reverse = by_detection[index]
            if (reverse[0][1] == id and
                    (len(options)<2 or options[1][0]-cost >= .12) and
                    (len(reverse)<2 or reverse[1][0]-cost >= .12)):
                matches[index] = id
        output = {}
        seen = set()
        for index,id in matches.items():
            track = self.tracks[id]
            state = 'reacquired' if track.missing else 'tracked'
            track.update(detections[index],captured_at_ns)
            output[index] = TrackedFace(id,detections[index],state)
            seen.add(id)
        # New IDs have deterministic spatial order only on first observation.
        for index in sorted(set(range(len(detections)))-set(matches),key=lambda i:detections[i].box):
            detection = detections[index]
            if by_detection[index] or len(self.tracks)>=16:
                output[index] = TrackedFace(None,detection,'ambiguous')
            else:
                id = self.next_id
                self.next_id += 1
                self.tracks[id] = _Track(id,detection,captured_at_ns)
                output[index] = TrackedFace(id,detection,'new')
                seen.add(id)
        missing = tuple(sorted(set(self.tracks)-seen))
        for id in missing:
            self.tracks[id].missing = True
        result = FrameTracks(self.frame_index,captured_at_ns,
                             tuple(output[i] for i in range(len(detections))),missing,tuple(expired))
        self.frame_index += 1
        return result


@dataclass
class _Person:
    id: int
    templates: list
    seen_ns: int
    verified_ns: int


@dataclass
class _Confirmation:
    target: int | None
    started_ns: int
    last_ns: int
    hits: int
    samples: list


class FaceTracker:
    """Session-local SFace identities, independent of disposable motion tracks.

    Only high-quality appearance evidence can enroll/reidentify a person.
    Geometry can suggest a <=1s continuity candidate, never assign identity
    without appearance. No features leave this class.
    """

    MATCH = .65
    NEW_PERSON_BELOW = .35
    MARGIN = .15
    MAX_PEOPLE = 32

    def __init__(self):
        self.motion = _MotionTracker()
        self.people = {}
        self.bindings = {}
        self.pending = {}
        self.next_id = 1
        self.last_ns = None
        self.diagnostics=[]
        self.confirm_checks={}
        self.pruned_checks={}

    @staticmethod
    def _wipe(samples):
        for sample in samples:
            sample.fill(0)
        samples.clear()

    def _forget_pending(self,key):
        pending=self.pending.pop(key,None)
        if pending is not None:
            self._wipe(pending.samples)

    @staticmethod
    def _vector(feature):
        import numpy as np
        if feature is None:
            return None
        value=np.asarray(feature,dtype=np.float32).reshape(-1)
        if value.size!=128 or not np.isfinite(value).all():
            raise ValueError('SFace özelliği sonlu 128 bileşen içermelidir.')
        norm=float(np.linalg.norm(value))
        if norm<1e-6:
            raise ValueError('SFace özelliği sıfır olamaz.')
        return value/norm

    @staticmethod
    def _similarity(person,vector):
        scores=sorted((float(template @ vector) for template in person.templates),reverse=True)
        return sum(scores[:2])/min(2,len(scores))

    def _confirm(self,key,target,vector,now):
        pending=self.pending.get(key)
        gap=None if pending is None else (now-pending.last_ns)/1e6
        stability=None if pending is None else float(pending.samples[-1] @ vector)
        reset=('first_observation' if pending is None else 'target_changed' if pending.target!=target
               else 'gap_exceeded' if gap>750 else 'feature_changed' if stability<.75 else 'none')
        if pending is None and key in self.pruned_checks:
            gap=self.pruned_checks[key]['gap_ms']
            reset=self.pruned_checks[key]['reason']
        if reset!='none':
            self._forget_pending(key)
            pending=_Confirmation(target,now,now,0,[])
            self.pending[key]=pending
        pending.last_ns=now
        pending.hits+=1
        if len(pending.samples)>=3:
            pending.samples.pop(0).fill(0)
        pending.samples.append(vector.copy())
        self.confirm_checks[key]=dict(hits=pending.hits,required_hits=3,
                                      span_ms=(now-pending.started_ns)/1e6,required_span_ms=250,
                                      confirmation_gap_ms=gap,max_gap_ms=750,
                                      stability=stability,stability_min=.75,reset=reset)
        return pending.hits>=3 and now-pending.started_ns>=250_000_000

    def clear(self):
        for person in self.people.values():
            self._wipe(person.templates)
        for key in list(self.pending):
            self._forget_pending(key)
        self.people.clear()
        self.bindings.clear()
        self.motion=_MotionTracker()
        self.next_id=1
        self.last_ns=None
        self.diagnostics=[]
        self.confirm_checks={}
        self.pruned_checks={}

    def update(self,detections,captured_at_ns,features=None):
        if features is None:
            features=[None]*len(detections)
        if len(features)!=len(detections):
            raise ValueError('Her yüz için bir özellik veya None gerekir.')
        vectors=[self._vector(feature) for feature in features]
        previous=self.last_ns
        motion=self.motion.update(detections,captured_at_ns)
        self.last_ns=captured_at_ns
        self.confirm_checks={}
        self.pruned_checks={}
        self.diagnostics=[dict(reason='unclassified',motion_state=f.state,
                               motion_expired=len(motion.expired_ids),gallery_count=len(self.people),
                               gallery_match_min=self.MATCH,new_person_below=self.NEW_PERSON_BELOW,
                               gallery_margin_min=self.MARGIN) for f in motion.faces]
        live_tracks=set(self.motion.tracks)
        for key in set(self.bindings)-live_tracks:
            del self.bindings[key]
        discarded=0
        for key,pending in list(self.pending.items()):
            if ((isinstance(key,int) and key not in live_tracks)
                    or captured_at_ns-pending.last_ns>750_000_000):
                self.pruned_checks[key]=dict(gap_ms=(captured_at_ns-pending.last_ns)/1e6,
                                             reason='motion_track_expired' if isinstance(key,int) and key not in live_tracks else 'gap_exceeded')
                self._forget_pending(key)
                discarded+=1
        for check in self.diagnostics:
            check['discarded_confirmations']=discarded
            check['discarded_gap_ms']=max((v['gap_ms'] for v in self.pruned_checks.values()),default=None)
            if discarded:
                check['discard_reason']='motion_track_expired' if any(v['reason']=='motion_track_expired' for v in self.pruned_checks.values()) else 'gap_exceeded'
        scores={(id,index):self._similarity(person,v) for id,person in self.people.items()
                for index,v in enumerate(vectors) if v is not None}
        ranked={i:sorted(((s,id) for (id,j),s in scores.items() if i==j),reverse=True)
                for i in range(len(detections))}
        for i,options in ranked.items():
            self.diagnostics[i].update(best_similarity=options[0][0] if options else None,
                                       gallery_margin=options[0][0]-options[1][0] if len(options)>1 else None)
        qualified={}
        for i,options in ranked.items():
            if not options or options[0][0]<self.MATCH:
                continue
            score,id=options[0]
            reverse=sorted((s,j) for (pid,j),s in scores.items() if pid==id)[::-1]
            if ((len(options)<2 or score-options[1][0]>=self.MARGIN) and reverse[0][1]==i
                    and (len(reverse)<2 or score-reverse[1][0]>=self.MARGIN)):
                qualified[i]=id
        output={}
        used=set()
        confirmation_keys=set()
        for i,id in qualified.items():
            track=motion.faces[i]
            key=track.track_id
            person=self.people[id]
            # Strong one-to-one appearance can resolve ambiguous geometry.
            # Reidentification confirmation belongs to the person, not a tracklet.
            confirm_key=('person',id)
            confirmation_keys.add(confirm_key)
            continuous=(person.seen_ns==previous and captured_at_ns-person.seen_ns<=750_000_000)
            if continuous or self._confirm(confirm_key,id,vectors[i],captured_at_ns):
                self.diagnostics[i]['reason']='identified' if continuous else 'reidentified'
                person.seen_ns=person.verified_ns=captured_at_ns
                if key is not None:
                    self.bindings[key]=id
                    self._forget_pending(key)
                self._forget_pending(confirm_key)
                output[i]=TrackedFace(id,detections[i],'tracked' if continuous else 'reacquired')
                used.add(id)
            else:
                self.diagnostics[i]['reason']='reid_confirming'
                output[i]=TrackedFace(None,detections[i],'pending')
            self.diagnostics[i].update(self.confirm_checks.get(confirm_key,{}))
        for i,track in enumerate(motion.faces):
            if i in output:
                continue
            key=track.track_id
            vector=vectors[i]
            id=self.bindings.get(key)
            person=self.people.get(id)
            # Geometry alone is only an explicitly unverified candidate. A new
            # low-quality face must never inherit a previously confirmed identity.
            if (vector is None and person is not None and id not in used
                    and track.state=='tracked'
                    and captured_at_ns-person.verified_ns<=1_000_000_000):
                output[i]=TrackedFace(None,detections[i],'coasting',candidate_id=id)
                self.diagnostics[i]['reason']='appearance_missing'
                self._forget_pending(key)
                continue
            if key is not None:
                self.bindings.pop(key,None)
            options=ranked[i]
            clearly_new=not options or options[0][0]<self.NEW_PERSON_BELOW
            if key is not None and vector is not None and clearly_new and len(self.people)<self.MAX_PEOPLE:
                # Recheck after another face enrolled in the same frame.
                if any(self._similarity(p,vector)>=self.NEW_PERSON_BELOW for p in self.people.values()):
                    self._forget_pending(key)
                    output[i]=TrackedFace(None,detections[i],'ambiguous')
                    self.diagnostics[i]['reason']='gallery_uncertain'
                    continue
                if self._confirm(key,None,vector,captured_at_ns):
                    self.diagnostics[i]['reason']='enrolled'
                    pending=self.pending.pop(key)
                    id=self.next_id
                    self.next_id+=1
                    self.people[id]=_Person(id,pending.samples,captured_at_ns,captured_at_ns)
                    self.bindings[key]=id
                    output[i]=TrackedFace(id,detections[i],'new')
                    used.add(id)
                else:
                    self.diagnostics[i]['reason']='enrollment_confirming'
                    output[i]=TrackedFace(None,detections[i],'pending')
                self.diagnostics[i].update(self.confirm_checks.get(key,{}))
            else:
                self.diagnostics[i]['reason']=('appearance_missing' if vector is None else
                                               'motion_ambiguous' if key is None else
                                               'gallery_full' if len(self.people)>=self.MAX_PEOPLE else 'gallery_uncertain')
                if key is not None:
                    self._forget_pending(key)
                output[i]=TrackedFace(None,detections[i],'pending' if vector is None else 'ambiguous')
        for key in list(self.pending):
            if ((not isinstance(key,int) and key not in confirmation_keys)
                    or (isinstance(key,int) and self.motion.tracks[key].missing)):
                self._forget_pending(key)
        missing=tuple(sorted(id for id,p in self.people.items() if id not in used and captured_at_ns-p.seen_ns<2_000_000_000))
        dormant=tuple(sorted(id for id,p in self.people.items() if id not in used and captured_at_ns-p.seen_ns>=2_000_000_000))
        result=FrameTracks(motion.frame_index,captured_at_ns,tuple(output[i] for i in range(len(detections))),missing,(),dormant)
        for vector in vectors:
            if vector is not None:
                vector.fill(0)
        return result

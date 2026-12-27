"""Bounded console-only scalar diagnostics; never serialize images/features."""

from collections import Counter
import json
import math
import time

REASONS=set('ok unavailable no_yunet_face yunet_nonfinite yunet_score_low face_too_small '
            'clipped_face eye_distance_low eye_tilt_high nose_off_center mouth_geometry '
            'association_iou_low association_ambiguous brightness_out_of_range sharpness_low '
            'exposure_clipped contrast_low '
            'descriptor_invalid feature_ready unclassified identified reidentified reid_confirming '
            'appearance_missing gallery_uncertain enrolled enrollment_confirming motion_ambiguous '
            'gallery_full'.split())
NUMBERS=set('face_score score_min min_side_px min_side_required eye_width_px eye_width_min '
            'eye_tilt_max eye_tilt nose_ratio nose_min nose_max mouth_ratio mouth_min mouth_max '
            'iou_min association_margin_min yunet_faces best_iou association_margin brightness '
            'brightness_min brightness_max sharpness sharpness_min motion_expired gallery_count '
            'p05 p95 contrast_span contrast_min black_fraction white_fraction clipped_fraction_max '
            'gallery_match_min new_person_below gallery_margin_min best_similarity gallery_margin '
            'hits required_hits span_ms required_span_ms confirmation_gap_ms max_gap_ms stability '
            'stability_min discarded_confirmations discarded_gap_ms'.split())
RESETS=set('first_observation target_changed gap_exceeded feature_changed motion_track_expired none'.split())


def scalars(check):
    if not isinstance(check,dict):
        return dict(reason='unavailable')
    reason=check.get('reason')
    output={'reason':reason if isinstance(reason,str) and reason in REASONS else 'unavailable'}
    for key in NUMBERS & check.keys():
        value=check[key]
        if value is None or (type(value) in (int,float) and math.isfinite(value)):
            output[key]=round(value,3) if isinstance(value,float) else value
    if check.get('reset') in RESETS:
        output['reset']=check['reset']
    if check.get('discard_reason') in RESETS:
        output['discard_reason']=check['discard_reason']
    if check.get('motion_state') in ('new','tracked','reacquired','ambiguous'):
        output['motion_state']=check['motion_state']
    return output


class CameraDiagnostics:
    def __init__(self,clock=time.monotonic):
        self.clock=clock
        self.last_emit=None
        self.frames=0
        self.reasons=Counter()
        self.latest=None

    def observe(self,appearance,identity,*,width,height,visible,frame_gap_ms,
                read_ms,landmark_ms,appearance_ms,tracking_ms):
        appearance=appearance if isinstance(appearance,list) else []
        identity=identity if isinstance(identity,list) else []
        faces=[]
        for i in range(visible):
            app=scalars(appearance[i] if i<len(appearance) else None)
            person=scalars(identity[i] if i<len(identity) else None)
            faces.append(dict(index=i,appearance=app,identity=person))
            self.reasons['appearance:'+app['reason']]+=1
            self.reasons['identity:'+person['reason']]+=1
            if person.get('reset') not in (None,'none'):
                self.reasons['reset:'+person['reset']]+=1
            if person.get('discard_reason'):
                self.reasons['discard:'+person['discard_reason']]+=1
        if not visible:
            self.reasons['no_mediapipe_face']+=1
        self.frames+=1
        self.latest=dict(visible_faces=visible,frame_size=[width,height],
                         frame_gap_ms=None if frame_gap_ms is None else round(frame_gap_ms,3),
                         read_ms=round(read_ms,3),landmark_ms=round(landmark_ms,3),
                         appearance_ms=round(appearance_ms,3),tracking_ms=round(tracking_ms,3),faces=faces)
        self.emit()

    def emit(self,force=False):
        now=self.clock()
        if not self.frames or (not force and self.last_emit is not None and now-self.last_emit<1):
            return
        message=dict(frames=self.frames,reasons=dict(self.reasons),**self.latest)
        print('[kamera-tani] '+json.dumps(message,ensure_ascii=False,allow_nan=False),flush=True)
        self.last_emit=now
        self.frames=0
        self.reasons.clear()

    def close(self):
        try:
            self.emit(force=True)
        finally:
            self.latest=None
            self.frames=0
            self.reasons.clear()

"""Offline active speaker check; no microphone, subtitle matching or raw files."""

from dataclasses import asdict,dataclass
import json
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from .active_speaker_media import media_info,decode_audio,video_frames,crop_parameters,talknet_crop
from .camera import FaceLandmarkerDetector
from .face_tracking import FaceTracker
from .talknet_backend import TalkNetCPU,ActiveSpeakerError,SOURCE_COMMIT,WEIGHTS_SHA256

SPEAKING='speaking'
NOT_SPEAKING='not_speaking'
UNKNOWN='unknown'
LABELS={SPEAKING:'Konuşuyor',NOT_SPEAKING:'Konuşmuyor',UNKNOWN:'Belirsiz'}


def file_digest(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def validate_report(path,source):
    path=Path(path)
    if path.suffix.lower()!='.json' or path.resolve()==Path(source).resolve():
        raise ActiveSpeakerError('Rapor için giriş videosundan farklı bir .json yolu kullanın.')
    if path.exists():
        try:previous=json.loads(path.read_text(encoding='utf-8'))
        except (ValueError,OSError):previous=None
        if not isinstance(previous,dict) or previous.get('kind')!='turkce-altyazi.active-speaker.v1':
            raise ActiveSpeakerError('Rapor yolu mevcut başka bir dosyaya ait; üzerine yazılmadı.')


def classify(score,audio_available,dbfs):
    if not audio_available:return UNKNOWN,'audio_missing'
    if dbfs < -45:return UNKNOWN,'audio_quiet'
    if score is None or not math.isfinite(score):return UNKNOWN,'score_unavailable'
    if score>=.5:return SPEAKING,'talknet_positive'
    if score<=-.5:return NOT_SPEAKING,'talknet_negative'
    return UNKNOWN,'score_margin'


def audio_state(pcm,coverage,index):
    left,right=max(0,index-1600),min(len(pcm),index+1600)
    if right<=left:return False,-math.inf
    values=pcm[left:right].astype(np.float64)/32768
    rms=float(np.sqrt(np.mean(values**2)))
    return bool(np.mean(coverage[left:right])>=.95),20*math.log10(rms) if rms else -math.inf


def contiguous_tracks(frames):
    segments=[]
    active={}
    for index,frame in enumerate(frames):
        present={face['id']:j for j,face in enumerate(frame['faces']) if face['id'] is not None}
        for id in set(active)-set(present):
            segments.append(active.pop(id))
        for id,j in present.items():
            if id not in active:active[id]=dict(id=id,indices=[],face_indices=[])
            active[id]['indices'].append(index)
            active[id]['face_indices'].append(j)
    return segments+list(active.values())


def summarize(frames,start,end):
    ids=sorted({face['id'] for frame in frames for face in frame['faces'] if face['id'] is not None})
    intervals=[]
    # Per known face, absence is explicitly unknown, not "not speaking".
    for id in ids:
        current=None
        for frame in frames:
            found=next((face for face in frame['faces'] if face['id']==id),None)
            state=found['state'] if found else UNKNOWN
            reason=found['reason'] if found else 'face_unavailable'
            if current is None or state!=current['state']:
                if current:intervals.append(current)
                current=dict(id=id,start=frame['time'],end=min(end,frame['time']+.04),state=state,reasons=[reason])
            else:
                current['end']=min(end,frame['time']+.04)
                if reason not in current['reasons']:current['reasons'].append(reason)
        if current:intervals.append(current)
    # Intervals with no reliable identity are visible even if no identity ever enrolled.
    current=None
    for frame in frames:
        available=any(face['id'] is not None for face in frame['faces'])
        if not available:
            if current is None:current=dict(id=None,start=frame['time'],end=min(end,frame['time']+.04),state=UNKNOWN,reasons=['no_reliable_face'])
            else:current['end']=min(end,frame['time']+.04)
        elif current:
            intervals.append(current);current=None
    if current:intervals.append(current)
    return sorted(intervals,key=lambda item:(item['start'],item['id'] or 0))


@dataclass
class ASDResult:
    path: Path
    info: object
    start: float
    end: float
    frames: list
    intervals: list
    timings: dict
    audio_stats: dict
    audio: np.ndarray
    audio_coverage: np.ndarray

    def report(self,path):
        # Deliberately omit identity templates, image crops and landmark arrays.
        validate_report(path,self.path)
        data=dict(kind='turkce-altyazi.active-speaker.v1',input=self.path.name,source_commit=SOURCE_COMMIT,weights_sha256=WEIGHTS_SHA256,
                  input_sha256=file_digest(self.path),
                  media=asdict(self.info),start=self.start,end=self.end,timings=self.timings,
                  audio_alignment=self.audio_stats,intervals=self.intervals,
                  frames=[dict(time=f['time'],faces=f['faces']) for f in self.frames])
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        Path(path).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')

    def close(self):
        self.audio.fill(0);self.audio_coverage.fill(False)
        self.frames.clear()


def analyze(path,*,start=0.,seconds=None):
    import cv2
    path=Path(path)
    if not path.is_file():raise ActiveSpeakerError(f'Video bulunamadı: {path}')
    signature=(path.stat().st_size,path.stat().st_mtime_ns)
    info=media_info(path)
    end=info.duration if seconds is None else min(info.duration,start+seconds)
    if not math.isfinite(start) or start<0 or start>=end or (seconds is not None and (not math.isfinite(seconds) or seconds<=0)):
        raise ActiveSpeakerError('Başlangıç/süre geçersiz veya video dışında.')
    if end-start>300:
        raise ActiveSpeakerError('Bellek sınırı: en fazla 300 saniye. --start ve --seconds ile kısa bölüm seçin.')
    began=time.perf_counter()
    pcm=coverage=None
    detector=tracker=model=reader=None
    segments=[]
    try:
        model=TalkNetCPU()
        stats={}
        pcm,coverage=decode_audio(path,info,start,end,stats)
        detector=FaceLandmarkerDetector();tracker=FaceTracker()
        frames=[];dimensions=None;last_progress=-5
        tracked_at=time.perf_counter()
        reader=video_frames(path,info,start,end)
        for t,image in reader:
            if image is None:
                tracks=tracker.update([],round(t*1e9),[])
            else:
                h,w=image.shape[:2]
                if dimensions is None:dimensions=(w,h)
                if dimensions!=(w,h):raise ActiveSpeakerError('Kayıt içinde görüntü boyutu değişiyor; sabit boyutlu kayıt kullanın.')
                scale=min(1,960/w)
                small=cv2.resize(image,(round(w*scale),round(h*scale))) if scale<1 else image
                detections=detector.detect(small,round((t-start)*1000))
                features=detector.appearance(small,detections)
                try:tracks=tracker.update(detections,round(t*1e9),features)
                finally:
                    for feature in features:
                        if feature is not None:feature.fill(0)
            observations=[dict(id=f.track_id,box=list(f.detection.box),state=UNKNOWN,
                               reason='identity_unavailable' if f.track_id is None else 'short_track',
                               raw_score=None,score=None) for f in tracks.faces]
            frames.append(dict(time=t,tracks=tracks,faces=observations))
            if t-start-last_progress>=5:
                print(f'Yüz takibi: {t:.2f}/{end:.2f}s (kayıt zamanı)',flush=True);last_progress=t-start
        detector.close();detector=None;tracker.clear();tracker=None
        tracking_seconds=time.perf_counter()-tracked_at
        if dimensions is None:raise ActiveSpeakerError('Seçilen bölümde görüntü yok.')
        segments=contiguous_tracks(frames)
        lookup={}
        accepted=[]
        for segment in segments:
            if len(segment['indices'])<10:continue
            boxes=[frames[i]['faces'][j]['box'] for i,j in zip(segment['indices'],segment['face_indices'])]
            parameters=crop_parameters(boxes,*dimensions)
            segment['crops']=np.empty((len(boxes),112,112),dtype=np.uint8)
            accepted.append(segment)
            for offset,(i,j) in enumerate(zip(segment['indices'],segment['face_indices'])):
                lookup.setdefault(i,[]).append((segment,offset,parameters[offset]))
        cropped_at=time.perf_counter()
        reader=video_frames(path,info,start,end)
        for i,(t,image) in enumerate(reader):
            for segment,offset,parameters in lookup.get(i,[]):
                if image is None:raise ActiveSpeakerError('İkinci okumada kare kayboldu; dosya değişmiş olabilir.')
                segment['crops'][offset]=talknet_crop(image,parameters)
        crop_seconds=time.perf_counter()-cropped_at
        inference_at=time.perf_counter()
        for number,segment in enumerate(accepted):
            indices=segment['indices']
            sample_start=round((frames[indices[0]]['time']-start)*16000)
            sample_end=sample_start+len(indices)*640
            raw=model.score(pcm[sample_start:min(sample_end,len(pcm))],segment['crops'])
            for offset,(i,j) in enumerate(zip(indices,segment['face_indices'])):
                observation=frames[i]['faces'][j]
                if math.isfinite(raw[offset]):
                    neighborhood=raw[max(0,offset-2):offset+3]
                    score=float(np.mean(neighborhood[np.isfinite(neighborhood)]))
                    observation.update(raw_score=float(raw[offset]),score=score)
                available,dbfs=audio_state(pcm,coverage,round((frames[i]['time']-start)*16000))
                state,reason=classify(observation['score'],available,dbfs)
                observation.update(state=state,reason=reason)
            segment['crops'].fill(0);del segment['crops']
            print(f'TalkNet: iz bölümü {number+1}/{len(accepted)} (CPU)',flush=True)
        inference_seconds=time.perf_counter()-inference_at
        if signature!=(path.stat().st_size,path.stat().st_mtime_ns):
            raise ActiveSpeakerError('Video işlem sırasında değişti; sonuçlar kullanılmadı.')
        elapsed=time.perf_counter()-began
        timings=dict(total_s=elapsed,tracking_s=tracking_seconds,cropping_s=crop_seconds,
                     inference_s=inference_seconds,media_s=end-start,rtf=elapsed/(end-start),
                     analysis_fps=len(frames)/elapsed,scored_segments=len(accepted),sampled_frames=len(frames))
        return ASDResult(path,info,start,end,frames,summarize(frames,start,end),timings,stats,pcm,coverage)
    except BaseException:
        if pcm is not None:pcm.fill(0)
        if coverage is not None:coverage.fill(False)
        raise
    finally:
        cleanup_failed=False
        if reader is not None:
            try:reader.close()
            except Exception:cleanup_failed=True
        for resource in (tracker,detector,model):
            if resource is not None:
                try:resource.clear() if resource is tracker else resource.close()
                except Exception:cleanup_failed=True
        for segment in segments:
            if 'crops' in segment:segment['crops'].fill(0)
        if cleanup_failed:
            raise ActiveSpeakerError('ASD model/takip kaynaklarının kapanışı doğrulanamadı.') from None


def review_result(path,report,start=0,seconds=None):
    path=Path(path);report=Path(report)
    if not path.is_file() or not report.is_file():raise ActiveSpeakerError('Video veya inceleme raporu bulunamadı.')
    if report.stat().st_size>64*1024*1024:raise ActiveSpeakerError('İnceleme raporu boyut sınırını aşıyor.')
    data=json.loads(report.read_text(encoding='utf-8'))
    if (data.get('kind')!='turkce-altyazi.active-speaker.v1' or data.get('input_sha256')!=file_digest(path)
            or data.get('weights_sha256')!=WEIGHTS_SHA256 or data.get('source_commit')!=SOURCE_COMMIT):
        raise ActiveSpeakerError('Rapor bu video veya model sürümüyle eşleşmiyor; yeniden analiz edin.')
    info=media_info(path)
    if not math.isfinite(start) or start<0 or (seconds is not None and (not math.isfinite(seconds) or seconds<=0)):
        raise ActiveSpeakerError('İnceleme başlangıcı/süresi geçersiz.')
    end=min(data['end'],start+seconds) if seconds is not None else data['end']
    frames=data['frames'];previous=-1
    sanitized=[]
    for frame in frames:
        t=frame['time']
        if not isinstance(t,(int,float)) or not math.isfinite(t) or not previous<t<info.duration:
            raise ActiveSpeakerError('İnceleme raporunda geçersiz kare zamanı.')
        previous=t
        if len(frame['faces'])>4:raise ActiveSpeakerError('İnceleme raporunda yüz sınırı aşıldı.')
        safe_faces=[]
        for face in frame['faces']:
            box=face['box'];id=face['id']
            if (face['state'] not in LABELS or (id is not None and (type(id) is not int or id<1))
                    or len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1 for v in box)
                    or not box[0]<box[2] or not box[1]<box[3]):
                raise ActiveSpeakerError('İnceleme raporunda geçersiz yüz sonucu.')
            for key in ('score','raw_score'):
                if face[key] is not None and (not isinstance(face[key],(int,float)) or not math.isfinite(face[key])):
                    raise ActiveSpeakerError('İnceleme raporunda geçersiz skor.')
            safe_faces.append({key:face[key] for key in ('id','box','state','reason','raw_score','score')})
        sanitized.append(dict(time=t,faces=safe_faces))
    selected=[frame for frame in sanitized if max(start,data['start'])<=frame['time']<end]
    if not selected or end-selected[0]['time']>300:raise ActiveSpeakerError('İncelenecek bölüm yok veya 300s sınırını aşıyor.')
    start=selected[0]['time']
    pcm,coverage=decode_audio(path,info,start,end)
    return ASDResult(path,info,start,end,selected,summarize(selected,start,end),data['timings'],data['audio_alignment'],pcm,coverage)


def run(path,*,start=0,seconds=None,no_preview=False,play_audio=False,report=None,review=None):
    result=None
    try:
        if report:validate_report(report,path)
        if review:print('İnceleme: mevcut rapor oynatılıyor; yeni model çıkarımı yapılmıyor.',flush=True)
        result=review_result(path,review,start,seconds) if review else analyze(path,start=start,seconds=seconds)
        if report:result.report(report)
        for interval in result.intervals:
            identity='Güvenilir yüz yok' if interval['id'] is None else f"Takip ID {interval['id']}"
            print(f"[{interval['start']:.3f} --> {interval['end']:.3f}] {identity}: {LABELS[interval['state']]}",flush=True)
        print(('Önceki raporun işlem ölçümü' if review else 'İşlem ölçümü')+
              ' (canlı gecikme değil): '+json.dumps(result.timings,ensure_ascii=False),flush=True)
        if not no_preview:
            from .active_speaker_preview import preview
            preview(result,play_audio=play_audio)
    finally:
        if result is not None:result.close()

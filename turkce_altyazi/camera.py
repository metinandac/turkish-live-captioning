"""OpenCV önizlemesi, MediaPipe yüz/ağız tespiti ve oturum içi izler."""

import hashlib
import math
from pathlib import Path
import tempfile
import time
import urllib.request

from .config import PROJECT_ROOT
from .face_tracking import FaceDetection, FaceTracker

MODEL_PATH = PROJECT_ROOT / 'models' / 'face_landmarker.task'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/1/face_landmarker.task')
MODEL_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
WINDOW = 'Turkce Altyazi - Kamera'


class CameraError(RuntimeError):
    """Kullanıcıya gösterilebilen kamera/model hatası."""


def ensure_model(path=MODEL_PATH, *, url=MODEL_URL, digest=MODEL_SHA256,
                 max_bytes=16*1024*1024, label='Face Landmarker'):
    """Only the public model is cached; camera frames are never saved."""
    temporary = None
    try:
        if not path.is_file():
            print(f'{label} modeli ilk kullanım için resmî kaynaktan indiriliyor.', flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read(max_bytes+1)
            if len(data)>max_bytes or hashlib.sha256(data).hexdigest()!=digest:
                raise CameraError('İndirilen yüz modelinin boyut/özet kontrolü başarısız.')
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as output:
                temporary = Path(output.name)
                output.write(data)
            temporary.replace(path)
        if path.stat().st_size>max_bytes or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise CameraError('Yüz modeli beklenen sürümle eşleşmiyor. README model kurulumunu kontrol edin.')
        return path
    except CameraError:
        raise
    except Exception as exc:
        raise CameraError('Yüz modeli indirilemedi veya okunamadı. İnternet ve models/ yazma iznini '
                          f'kontrol edin. Hata türü: {type(exc).__name__}') from None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


class FaceLandmarkerDetector:
    def __init__(self):
        import cv2
        import mediapipe as mp

        self.cv, self.mp = cv2, mp
        model = ensure_model()
        options = mp.tasks.vision.FaceLandmarkerOptions(
            # Native file opening on Windows fails for some Turkish paths.
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes(),
                                              delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=4,
            min_face_detection_confidence=.5, min_face_presence_confidence=.5,
            min_tracking_confidence=.5, output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.lip_indices = sorted({index for edge in mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS
                                   for index in (edge.start,edge.end)})
        from .face_appearance import FaceAppearance
        self.appearance_model=FaceAppearance()
        try:
            self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        except BaseException:
            self.appearance_model.close()
            raise

    def detect(self, frame, timestamp_ms):
        rgb = self.cv.cvtColor(frame,self.cv.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb)
        result = self.landmarker.detect_for_video(image,timestamp_ms)
        detections = []
        for landmarks in result.face_landmarks:
            if len(landmarks)<=max(self.lip_indices):
                raise CameraError('MediaPipe yüz noktalarının biçimi beklenenden farklı.')
            if not all(math.isfinite(point.x) and math.isfinite(point.y) for point in landmarks):
                raise CameraError('MediaPipe sonlu olmayan yüz koordinatları üretti.')
            points = [(min(1.,max(0.,point.x)),min(1.,max(0.,point.y))) for point in landmarks]
            box = (min(x for x,y in points),min(y for x,y in points),
                   max(x for x,y in points),max(y for x,y in points))
            detections.append(FaceDetection(box,tuple(points[i] for i in self.lip_indices)))
        return detections

    def close(self):
        try:
            self.landmarker.close()
        finally:
            self.appearance_model.close()

    def appearance(self,frame,detections):
        return self.appearance_model.extract(frame,detections)


class CameraOverlay:
    def __init__(self):
        from PIL import ImageFont
        # OpenCV's Hershey font cannot display the Turkish ü in 'Yüz'.
        for name in ('arial.ttf','DejaVuSans.ttf'):
            try:
                self.font = ImageFont.truetype(name,20)
                break
            except OSError:
                pass
        else:
            self.font = ImageFont.load_default(size=20)

    def draw(self, cv, frame, result, origin_ns):
        import numpy as np
        from PIL import Image, ImageDraw

        height,width = frame.shape[:2]
        def pixel(point):
            return round(point[0]*(width-1)),round(point[1]*(height-1))
        labels = []
        for face in result.faces:
            detection = face.detection
            color = (0,190,0) if face.track_id is not None else (0,180,255)
            x1,y1,x2,y2 = detection.box
            left,top = pixel((x1,y1))
            cv.rectangle(frame,(left,top),pixel((x2,y2)),color,2)
            xs,ys = zip(*detection.mouth)
            cv.rectangle(frame,pixel((min(xs),min(ys))),pixel((max(xs),max(ys))),(255,170,0),1)
            for point in detection.mouth:
                cv.circle(frame,pixel(point),1,(255,170,0),-1)
            text = f'Takip ID {face.track_id}' if face.track_id is not None else 'Kimlik belirsiz'
            if face.state=='pending':
                text='Kimlik bekliyor'
            if face.state=='coasting':
                text=f'Kimlik bekliyor (önceki ID {face.candidate_id})'
            if face.state=='reacquired':
                text += ' (yeniden)'
            labels.append(((left,max(64,top-26)),text))
        image = Image.fromarray(cv.cvtColor(frame,cv.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        header = f'Görünen yüz: {result.visible_count} | Kare {result.frame_index} | t={(result.captured_at_ns-origin_ns)/1e9:.3f}s | q: kapat'
        history=''
        if result.missing_ids:
            history += 'Kimlik kısa kayıp: '+','.join(map(str,result.missing_ids))
        if result.dormant_ids:
            history += ' | Oturum belleğinde: '+','.join(map(str,result.dormant_ids))
        for position,text in [((8,8),header),((8,34),history),*labels]:
            draw.text(position,text,font=self.font,fill='white',stroke_width=2,stroke_fill='black')
        return cv.cvtColor(np.asarray(image),cv.COLOR_RGB2BGR)


def camera_check(camera=0, *, cv_backend=None, detector_factory=FaceLandmarkerDetector,
                 overlay_factory=CameraOverlay, clock=time.monotonic_ns,diagnostics=False):
    """Keep only the latest FrameTracks; do not record images or histories."""
    if type(camera) is not int or camera<0:
        raise CameraError('Kamera numarası sıfır veya pozitif bir tam sayı olmalıdır.')
    if cv_backend is None:
        try:
            import cv2 as cv_backend
        except ImportError:
            raise CameraError('Kamera bağımlılıkları eksik. Kurulum: python -m pip install -e ".[camera]"') from None
    cv = cv_backend
    capture = detector = tracker = None
    window_created = False
    latest = None
    from .camera_diagnostics import CameraDiagnostics
    reporter=CameraDiagnostics() if diagnostics else None
    try:
        try:
            detector = detector_factory()
            overlay = overlay_factory()
        except ImportError:
            raise CameraError('MediaPipe/Pillow eksik. Kurulum: python -m pip install -e ".[camera]"') from None
        capture = cv.VideoCapture(camera)
        if not capture.isOpened():
            raise CameraError(f'Kamera {camera} açılamadı. Kamera numarasını, Windows kamera izinlerini '
                              've kamerayı kullanan diğer uygulamaları kontrol edin.')
        try:
            cv.namedWindow(WINDOW,cv.WINDOW_NORMAL)
        except cv.error:
            raise CameraError('OpenCV penceresi açılamadı. Masaüstü oturumunu ve GUI içeren '
                              'opencv-contrib-python kurulumunu kontrol edin.') from None
        window_created = True
        tracker = FaceTracker()
        origin = clock()
        last_ms = -1
        previous_capture=None
        print(f'Kamera {camera}: q, pencereyi kapatma veya Ctrl+C ile çıkın. Görüntü kaydedilmez.',flush=True)
        while True:
            read_started=time.perf_counter()
            try:
                ok,frame = capture.read()
            except Exception:
                raise CameraError('Kamera görüntüsü okunurken hata oluştu; bağlantıyı kontrol edin.') from None
            captured_at = clock()
            read_ms=(time.perf_counter()-read_started)*1000
            if not ok or frame is None or frame.size==0:
                raise CameraError('Kameradan görüntü okunamadı; bağlantıyı ve kamera kullanımını kontrol edin.')
            # Tasks API needs increasing integer milliseconds; retain original ns in results.
            timestamp_ms = max(last_ms+1,(captured_at-origin)//1_000_000)
            started=time.perf_counter()
            detections = detector.detect(frame,timestamp_ms)
            landmark_ms=(time.perf_counter()-started)*1000
            last_ms = timestamp_ms
            started=time.perf_counter()
            features=detector.appearance(frame,detections)
            appearance_ms=(time.perf_counter()-started)*1000
            started=time.perf_counter()
            try:
                latest = tracker.update(detections,captured_at,features)
            finally:
                for feature in features:
                    if feature is not None:
                        feature.fill(0)
                features=[]
            if reporter is not None:
                reporter.observe(detector.appearance_model.diagnostics,tracker.diagnostics,
                                 width=frame.shape[1],height=frame.shape[0],visible=len(detections),
                                 frame_gap_ms=None if previous_capture is None else (captured_at-previous_capture)/1e6,
                                 read_ms=read_ms,landmark_ms=landmark_ms,appearance_ms=appearance_ms,
                                 tracking_ms=(time.perf_counter()-started)*1000)
            previous_capture=captured_at
            # imshow can recreate a window closed during inference. Do not reopen it.
            if latest.frame_index>0:
                try:
                    if cv.getWindowProperty(WINDOW,cv.WND_PROP_VISIBLE)<1:
                        break
                except cv.error:
                    break
            cv.imshow(WINDOW,overlay.draw(cv,frame,latest,origin))
            if cv.waitKey(1)&0xff==ord('q'):
                break
            try:
                if cv.getWindowProperty(WINDOW,cv.WND_PROP_VISIBLE)<1:
                    break
            except cv.error:
                break  # User closed a native window before the property query.
        return None
    except KeyboardInterrupt:
        print('Ctrl+C: kamera kontrolü durduruluyor.',flush=True)
    except CameraError:
        raise
    except Exception as exc:
        raise CameraError(f'Kamera/yüz işleme başarısız. Hata türü: {type(exc).__name__}') from None
    finally:
        failed = False
        diagnostics_failed=False
        if reporter is not None:
            try:
                reporter.close()
            except Exception:
                diagnostics_failed=True
        if tracker is not None:
            try:
                tracker.clear()
            except Exception:
                failed=True
        latest=None
        frame=None
        detections=[]
        for resource in (capture,detector):
            if resource is not None:
                try:
                    resource.release() if resource is capture else resource.close()
                except Exception:
                    failed = True
        if window_created:
            try:
                cv.destroyAllWindows()
            except Exception:
                failed = True
        if failed:
            raise CameraError('Kamera/pencere kaynaklarının kapanışı doğrulanamadı.') from None
        elif diagnostics_failed:
            raise CameraError('Kamera tanılama çıktısı terminale yazılamadı; kamera kaynakları kapatıldı.') from None
        else:
            print('Kamera ve yüz modeli kaynakları serbest bırakıldı.',flush=True)

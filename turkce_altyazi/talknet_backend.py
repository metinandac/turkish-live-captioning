"""Pinned official TalkNet/TalkSet inference, CPU only."""

from .config import PROJECT_ROOT

SOURCE_COMMIT='6d6821479af485e251c4991487e40573b42181b4'
WEIGHTS_SHA256='d985ddd07dca08864a28337726f5b7d91b6426bebc7327f0e9b21cf9ff1cc937'
WEIGHTS_URL='https://drive.usercontent.google.com/download?id=1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea&export=download&confirm=t'


class ActiveSpeakerError(RuntimeError):
    pass


class TalkNetCPU:
    def __init__(self,threads=4):
        import torch
        from .camera import ensure_model
        from ._talknet.talkNetModel import talkNetModel
        from ._talknet.loss import lossAV

        torch.set_num_threads(threads)
        path=ensure_model(PROJECT_ROOT/'models'/'talknet'/'pretrain_TalkSet.model',url=WEIGHTS_URL,
                          digest=WEIGHTS_SHA256,max_bytes=100*1024*1024,label='TalkNet TalkSet')
        state=torch.load(path,map_location='cpu',weights_only=True)
        self.model=talkNetModel().cpu().eval()
        self.head=lossAV().cpu().eval()
        self.model.load_state_dict({k[6:]:v for k,v in state.items() if k.startswith('model.')},strict=True)
        self.head.load_state_dict({k[7:]:v for k,v in state.items() if k.startswith('lossAV.')},strict=True)

    def score(self,pcm16,faces):
        """25Hz 112x112 gray uint8 + aligned 16kHz PCM16 -> raw class-1 logits."""
        import numpy as np
        import torch
        import python_speech_features

        if pcm16.dtype!=np.int16 or faces.dtype!=np.uint8 or faces.ndim!=3 or faces.shape[1:]!=(112,112):
            raise ActiveSpeakerError('TalkNet girdisi PCM16 ve 112x112 gri kareler olmalıdır.')
        mfcc=python_speech_features.mfcc(pcm16,16000,numcep=13,winlen=.025,winstep=.010)
        count=min(len(faces),(len(mfcc)//4))
        if count<10:
            return np.full(len(faces),np.nan)
        visual=faces[:count]
        audio=mfcc[:count*4]
        ensemble=[]
        # The upstream durationSet is a Python set: repeats reduce to 1..6.
        with torch.inference_mode():
            for duration in range(1,7):
                scores=[]
                for start in range(0,count,duration*25):
                    end=min(count,start+duration*25)
                    a=torch.as_tensor(audio[start*4:end*4],dtype=torch.float32).unsqueeze(0)
                    v=torch.as_tensor(visual[start:end],dtype=torch.float32).unsqueeze(0)
                    a=self.model.forward_audio_frontend(a)
                    v=self.model.forward_visual_frontend(v)
                    a,v=self.model.forward_cross_attention(a,v)
                    out=self.model.forward_audio_visual_backend(a,v)
                    scores.extend(self.head(out,labels=None).tolist())
                ensemble.append(scores)
        result=np.full(len(faces),np.nan)
        result[:count]=np.mean(ensemble,axis=0)
        return result

    def close(self):
        self.model=None
        self.head=None

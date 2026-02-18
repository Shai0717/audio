import torch
import os
import torchaudio
from pyannote.audio import Pipeline
from modules.utils import release_vram

# 윈도우 호환성 패치 (필수)
if not hasattr(torchaudio, "set_audio_backend"):
    torchaudio.set_audio_backend = lambda backend: None


def run_diarization(wav_path, hf_token, num_speakers=None, min_speakers=None, max_speakers=None,
                    model_name="pyannote/speaker-diarization-community-1",
                    min_duration=0.3, gap=0.0, sensitivity=0.7, progress=None):
    release_vram()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔄 Diarization Device: {device}")
    print(f"👉 사용 모델: {model_name}")

    if progress: progress(0.1, desc="오디오 미리 읽는 중... (Windows 호환)")

    try:
        # 1. [핵심] 오디오 미리 읽기 (Windows 에러 방지)
        waveform, sample_rate = torchaudio.load(wav_path)
        waveform = waveform.to(device)
        input_data = {"waveform": waveform, "sample_rate": sample_rate}
        print(f"✅ 오디오 로드 완료: {sample_rate}Hz")

        if progress: progress(0.2, desc=f"모델 로딩 중... ({model_name})")

        # 2. 파이프라인 로드
        if hf_token:
            os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

        pipeline = None
        try:
            pipeline = Pipeline.from_pretrained(model_name)
        except Exception:
            try:
                pipeline = Pipeline.from_pretrained(model_name, use_auth_token=hf_token)
            except:
                pass

        if pipeline is None:
            raise ValueError(f"모델 로드 실패 ({model_name}). 토큰을 확인하세요.")

        pipeline.to(device)

        # 3. 파라미터 설정
        inference_kwargs = {}
        if num_speakers is not None and int(num_speakers) > 0:
            inference_kwargs["num_speakers"] = int(num_speakers)
            print(f"👉 고정 인원: {int(num_speakers)}명")
        else:
            if min_speakers is not None and int(min_speakers) > 0:
                inference_kwargs["min_speakers"] = int(min_speakers)
            if max_speakers is not None and int(max_speakers) > 0:
                inference_kwargs["max_speakers"] = int(max_speakers)

        if progress: progress(0.4, desc="화자 분리 분석 실행 중...")

        # 4. 실행
        # 여기서 'DiarizeOutput'이라는 포장지에 싸인 결과가 나옵니다.
        raw_output = pipeline(input_data, **inference_kwargs)

        # ==========================================================
        # 🎁 [핵심 해결] 포장지(DiarizeOutput) 뜯기
        # 이 부분이 없으면 뒤쪽 코드들이 "write_rttm이 없다"며 에러를 냅니다.
        # ==========================================================
        diarization = raw_output

        # 최신 버전(4.0) 대응: .speaker_diarization 속성에 진짜 데이터가 있음
        if hasattr(raw_output, "speaker_diarization"):
            diarization = raw_output.speaker_diarization
            print("✅ 결과 추출 완료: .speaker_diarization 사용")
        # 구버전 대응
        elif hasattr(raw_output, "annotation"):
            diarization = raw_output.annotation
            print("✅ 결과 추출 완료: .annotation 사용")

        del pipeline
        release_vram()

        # 이제 '진짜 Annotation 객체'가 리턴됩니다.
        return diarization

    except Exception as e:
        release_vram()
        print(f"❌ Diarization Error: {e}")
        raise e
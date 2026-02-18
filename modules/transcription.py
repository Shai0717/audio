import torch
import os
import whisperx
import gc
import json

# 호환성 패치
try:
    from pyannote.audio.core.inference import Inference

    original_inference_init = Inference.__init__


    def patched_inference_init(self, *args, **kwargs):
        if "use_auth_token" in kwargs: del kwargs["use_auth_token"]
        original_inference_init(self, *args, **kwargs)


    Inference.__init__ = patched_inference_init
except ImportError:
    pass


def run_whisperx(wav_path, diarization, model_size="large-v3", language="auto", device="cuda", progress=None):
    """
    WhisperX 실행 및 Label Studio 호환 JSON 생성
    """
    try:
        print(f"🚀 WhisperX 시작: {os.path.basename(wav_path)}")

        # 1. 모델 로드
        model = whisperx.load_model(model_size, device, compute_type="float16",
                                    language=language if language != "auto" else None)

        # 2. 받아쓰기
        audio = whisperx.load_audio(wav_path)
        result = model.transcribe(audio, batch_size=16)

        # 메모리 정리
        model = None
        gc.collect()
        torch.cuda.empty_cache()

        # 3. 정렬 (Alignment)
        if progress: progress(0.7, desc="🔧 싱크 보정 중...")
        model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
        aligned_result = whisperx.align(result["segments"], model_a, metadata, audio, device,
                                        return_char_alignments=False)

        model_a = None
        gc.collect()
        torch.cuda.empty_cache()

        # 4. 결과 정리
        final_result = aligned_result
        full_script = []

        # 5. [핵심] Label Studio 포맷으로 변환용 데이터 준비
        label_studio_results = []

        for segment in final_result["segments"]:
            start = segment['start']
            end = segment['end']
            text = segment['text'].strip()
            speaker = segment.get('speaker', 'Unknown')  # 화자 정보가 없으면 Unknown

            # 스크립트 텍스트 생성
            line = f"[{speaker}] ({start:.2f}s ~ {end:.2f}s): {text}"
            full_script.append(line)

            # Label Studio 포맷 데이터 추가
            # (1) 화자 라벨
            label_studio_results.append({
                "from_name": "label",
                "to_name": "audio",
                "type": "labels",
                "value": {
                    "start": start,
                    "end": end,
                    "labels": [speaker]
                }
            })
            # (2) 텍스트 내용
            label_studio_results.append({
                "from_name": "transcription",
                "to_name": "audio",
                "type": "textarea",
                "value": {
                    "start": start,
                    "end": end,
                    "text": [text]
                }
            })

        # 6. 저장 (Label Studio 호환 포맷)
        output_dir = os.path.dirname(wav_path)
        file_base = os.path.splitext(os.path.basename(wav_path))[0]

        # 편집기가 찾는 파일명: "파일명_label_studio.json"
        json_filename = f"{file_base}_label_studio.json"
        json_path = os.path.join(output_dir, json_filename)

        final_json = [{
            "data": {"audio": os.path.basename(wav_path)},
            "predictions": [{
                "model_version": "v1",
                "result": label_studio_results
            }]
        }]

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(final_json, f, ensure_ascii=False, indent=2)

        print(f"✅ JSON 저장 완료: {json_path}")

        return "\n".join(full_script), json_path, final_result

    except Exception as e:
        print(f"❌ WhisperX 에러: {e}")
        import traceback
        traceback.print_exc()
        return f"에러: {e}", None, None


def run_whisper(wav_path, diarization, model_name, language, prompt, progress=None):
    return run_whisperx(wav_path, diarization, model_name, language, "cuda", progress)
import gradio as gr
import whisperx
import torch
import os
import json
import pandas as pd
import gc
from datetime import datetime
from modules.utils import convert_to_wav


# =============================================================================
# 🛠️ 보조 함수: SRT 변환
# =============================================================================
def format_timestamp(seconds):
    """초 단위 시간을 SRT 형식(00:00:00,000)으로 변환"""
    if seconds is None: return "00:00:00,000"
    millis = int((seconds - int(seconds)) * 1000)
    seconds = int(seconds)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


def save_to_srt(segments, output_path):
    """WhisperX 결과 세그먼트를 SRT 파일로 저장"""
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, start=1):
                start = format_timestamp(seg.get('start', 0))
                end = format_timestamp(seg.get('end', 0))
                text = seg.get('text', '').strip()

                f.write(f"{i}\n")
                f.write(f"{start} --> {end}\n")
                f.write(f"{text}\n\n")
        return True
    except Exception as e:
        print(f"❌ SRT 저장 실패: {e}")
        return False


# =============================================================================
# 🎤 WhisperX 실행 함수
# =============================================================================
def run_whisperx(audio_file, model_size, language, prompt, save_json, output_dir, progress=gr.Progress()):
    if not audio_file:
        return "❌ 오디오 파일을 업로드해주세요.", None, None

    # 1. 오디오 변환
    progress(0.1, desc="오디오 변환 중...")
    wav_path = convert_to_wav(audio_file)
    if not wav_path:
        return "❌ 오디오 변환 실패", None, None

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        print(f"🚀 WhisperX 시작 (Device: {device}, Model: {model_size}, Prompt: {prompt})")

        # 2. 모델 로드
        progress(0.2, desc="모델 로드 중...")
        model = whisperx.load_model(model_size, device, compute_type=compute_type, language=language)

        # 3. 전사 (Transcribe) - 프롬프트 적용
        progress(0.4, desc="텍스트 인식 중...")
        audio = whisperx.load_audio(wav_path)

        # 프롬프트 옵션 처리
        transcribe_options = {"batch_size": 16}
        if prompt and prompt.strip():
            transcribe_options["initial_prompt"] = prompt.strip()

        result = model.transcribe(audio, **transcribe_options)

        # 메모리 정리
        del model
        gc.collect()
        torch.cuda.empty_cache()

        # 4. 정렬 (Alignment)
        progress(0.7, desc="타임스탬프 보정 중...")
        try:
            model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
            result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
            del model_a
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"⚠️ 정렬(Alignment) 건너뜀: {e}")

        # 5. 결과 저장
        progress(0.9, desc="파일 저장 중...")
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(audio_file))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 데이터 리스트 변환
        segments_data = []
        for seg in result['segments']:
            segments_data.append({
                "start": seg.get('start'),
                "end": seg.get('end'),
                "speaker": "UNKNOWN",
                "text": seg.get('text', '').strip()
            })

        output_files = []

        # (1) 자막(.srt) 저장 (무조건 생성)
        srt_filename = f"{base_name}_whisper_{timestamp}.srt"
        srt_path = os.path.join(output_dir, srt_filename)
        save_to_srt(result['segments'], srt_path)
        output_files.append(srt_path)

        # (2) JSON 저장 (체크박스 옵션)
        json_path = None
        if save_json:
            json_filename = f"{base_name}_whisper_{timestamp}.json"
            json_path = os.path.join(output_dir, json_filename)
            final_data = {"audio_path": wav_path, "segments": segments_data}
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(final_data, f, ensure_ascii=False, indent=4)
            output_files.append(json_path)

        # 결과 반환
        df = pd.DataFrame(segments_data)
        status_msg = f"✅ 완료! {len(output_files)}개 파일 생성됨\n(가장 최근 파일: {srt_filename})"

        return status_msg, output_files, df

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"❌ 오류 발생: {str(e)}", None, None


# =============================================================================
# 🖥️ 탭 생성 함수 (레이아웃 반영)
# =============================================================================
def create_whisper_tab(base_dir):
    with gr.TabItem("🗣️ WhisperX"):
        with gr.Row():
            # --- 왼쪽: 파일 업로드 및 실행 ---
            with gr.Column(scale=2):
                with gr.Group():
                    gr.Markdown("### 📂 파일 업로드")
                    wx_audio = gr.Audio(type="filepath", label="미디어 파일")

                # 옵션 체크박스
                wx_save_json = gr.Checkbox(label="💾 학습용 데이터(.json) 결과에 포함", value=True)

                # 실행 버튼 (주황색 스타일)
                btn_run_wx = gr.Button("🚀 자막 생성 시작", variant="primary")

                # 상태 및 결과 파일
                with gr.Group():
                    gr.Markdown("### 📊 상태")
                    wx_status = gr.Textbox(label="진행 상태", interactive=False)
                    wx_file = gr.File(label="결과 파일 (SRT, JSON)")

            # --- 오른쪽: 설정 및 미리보기 ---
            with gr.Column(scale=3):
                with gr.Group():
                    gr.Markdown("### 🛠️ WhisperX 설정")

                    # 모델 선택
                    wx_model = gr.Dropdown(
                        choices=["base", "small", "medium", "large-v2", "large-v3"],
                        value="large-v3", label="모델 크기"
                    )

                    # 언어 선택
                    wx_lang = gr.Dropdown(
                        choices=["ko", "en", "ja", "zh", None],
                        value=None, label="언어 (auto = 자동 감지)"
                    )

                    # 프롬프트 입력
                    wx_prompt = gr.Textbox(
                        label="프롬프트",
                        placeholder="고유명사, 전문용어 등 인식을 돕기 위한 단어를 입력하세요.",
                        lines=1
                    )

                # 텍스트 미리보기
                with gr.Group():
                    gr.Markdown("### 📜 텍스트 미리보기")
                    wx_output = gr.Dataframe(
                        headers=["start", "end", "speaker", "text"],
                        datatype=["number", "number", "str", "str"],
                        label="인식 결과"
                    )

        # 실행 이벤트
        btn_run_wx.click(
            fn=lambda a, m, l, p, j: run_whisperx(a, m, l, p, j, base_dir),
            inputs=[wx_audio, wx_model, wx_lang, wx_prompt, wx_save_json],
            outputs=[wx_status, wx_file, wx_output]
        )
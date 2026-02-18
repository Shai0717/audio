import gradio as gr
import os
import torch
import gc
import json
import pandas as pd
from datetime import datetime
import whisperx
from pyannote.audio import Pipeline
from modules.utils import convert_to_wav
# [중요] 사용자가 유지한 demucs.py에서 함수 불러오기
from modules.demucs import extract_vocals


def save_files(output_dir, base_name, segments, timestamp):
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, f"{base_name}_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"segments": segments}, f, ensure_ascii=False, indent=4)
    return [json_path]


def run_analysis_final(
        main_audio, extra_audio,
        use_bgm, use_diar, use_sub, save_data,
        pyannote_model, whisper_model, lang, compute_type,
        num_speakers, gap, sensitivity, min_duration, prompt,
        hf_token, base_dir, progress=gr.Progress()
):
    if not main_audio: return "❌ 메인 오디오 파일이 없습니다.", None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, f"Project_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_name = os.path.splitext(os.path.basename(main_audio))[0]
    final_segments = []

    try:
        # 1. 배경음 분리 (사용자 demucs.py 사용)
        target_audio = main_audio
        if use_bgm:
            # high_quality=False로 기본 전달 (필요시 True로 변경 가능)
            separated = extract_vocals(main_audio, output_dir, high_quality=False, progress=progress)
            if separated and os.path.exists(separated):
                target_audio = separated

        # 2. WAV 변환
        progress(0.2, desc="오디오 포맷 변환 중...")
        wav_path = convert_to_wav(target_audio)

        # 3. Whisper (음성 인식)
        whisper_segs = []
        if use_sub or use_diar:
            progress(0.4, desc=f"텍스트 인식 중 ({whisper_model})...")
            model = whisperx.load_model(whisper_model, device, compute_type=compute_type, language=lang)
            opts = {"batch_size": 16}
            if prompt: opts["initial_prompt"] = prompt

            audio = whisperx.load_audio(wav_path)
            result = model.transcribe(audio, **opts)

            try:
                model_a, meta = whisperx.load_align_model(language_code=result["language"], device=device)
                result = whisperx.align(result["segments"], model_a, meta, audio, device, return_char_alignments=False)
            except:
                pass

            whisper_segs = result["segments"]
            del model
            gc.collect()
            torch.cuda.empty_cache()

        # 4. 화자 분리
        if use_diar:
            if not hf_token: return "❌ 화자 분리를 위해서는 토큰이 필요합니다.", None
            progress(0.6, desc="화자 분리 중 (Pyannote)...")
            pipeline = Pipeline.from_pretrained(pyannote_model, use_auth_token=hf_token).to(torch.device(device))
            diarization = pipeline(wav_path, min_speakers=num_speakers if num_speakers > 0 else None,
                                   max_speakers=num_speakers if num_speakers > 0 else None)

            diar_df = pd.DataFrame(diarization.itertracks(yield_label=True), columns=['segment', 'label', 'speaker'])
            diar_df['start'] = diar_df['segment'].apply(lambda x: x.start)
            diar_df['end'] = diar_df['segment'].apply(lambda x: x.end)

            assigned = whisperx.assign_word_speakers(diar_df, {"segments": whisper_segs})
            for seg in assigned["segments"]:
                final_segments.append(
                    {"start": seg["start"], "end": seg["end"], "speaker": seg.get("speaker", "SPEAKER_00"),
                     "text": seg["text"].strip()})
            del pipeline
            gc.collect()
            torch.cuda.empty_cache()
        else:
            for seg in whisper_segs:
                final_segments.append(
                    {"start": seg["start"], "end": seg["end"], "speaker": "SPEAKER_00", "text": seg["text"].strip()})

        # 5. 추가 오디오
        if extra_audio:
            progress(0.8, desc="추가 오디오 처리 중...")
            ext_wav = convert_to_wav(extra_audio)
            model = whisperx.load_model(whisper_model, device, compute_type=compute_type, language=lang)
            res = model.transcribe(whisperx.load_audio(ext_wav), batch_size=16)
            for seg in res["segments"]:
                final_segments.append(
                    {"start": seg["start"], "end": seg["end"], "speaker": "SPEAKER_EXTRA", "text": seg["text"].strip()})
            del model
            gc.collect()
            torch.cuda.empty_cache()

        # 6. 저장
        final_segments.sort(key=lambda x: x['start'])
        saved_files = []
        if save_data:
            progress(0.9, desc="결과 파일 저장 중...")
            saved_files = save_files(output_dir, base_name, final_segments, timestamp)

        return f"✅ 분석 완료! (폴더: {os.path.basename(output_dir)})", saved_files

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"❌ 오류 발생: {str(e)}", None


def create_analysis_tab(base_dir, hf_token):
    with gr.TabItem("🚀 통합 분석"):
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Group():
                    gr.Markdown("### 📂 파일 업로드")
                    f_main = gr.Audio(label="메인 오디오 (화자 분리 O)", type="filepath")
                    f_extra = gr.Audio(label="추가 오디오 (화자 분리 X -> SPEAKER_EXTRA)", type="filepath")
                with gr.Row():
                    chk_bgm = gr.Checkbox(label="배경음 분리", value=False)
                    chk_diar = gr.Checkbox(label="화자 분리", value=True)
                    chk_sub = gr.Checkbox(label="자막 생성", value=True)
                chk_save = gr.Checkbox(label="💾 데이터 저장", value=True)
                btn_run = gr.Button("🚀 실행", variant="primary")
                txt_status = gr.Textbox(label="상태", interactive=False)
                file_out = gr.File(label="결과물")

            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("### 🛠 설정")
                    dd_py = gr.Dropdown(["pyannote/speaker-diarization-3.1"], value="pyannote/speaker-diarization-3.1",
                                        label="Pyannote 모델")
                    dd_wh = gr.Dropdown(["large-v2", "large-v3", "medium", "base"], value="large-v3",
                                        label="Whisper 모델")
                    dd_lang = gr.Dropdown(["ko", "en", "ja", None], value="ko", label="언어")
                    dd_compute = gr.Radio(["float16", "int8"], value="float16", label="연산 정밀도")
                    num_spk = gr.Number(label="인원수(0=자동)", value=0, precision=0)
                    sl_gap = gr.Slider(0, 3, 0, step=0.1, label="Gap")
                    sl_sens = gr.Slider(0, 1, 0.7, step=0.1, label="Sensitivity")
                    sl_dur = gr.Slider(0, 2, 0.3, step=0.1, label="Min Duration")
                    txt_prompt = gr.Textbox(label="프롬프트", lines=2)

        btn_run.click(
            fn=lambda *args: run_analysis_final(*args, hf_token=hf_token, base_dir=base_dir),
            inputs=[f_main, f_extra, chk_bgm, chk_diar, chk_sub, chk_save, dd_py, dd_wh, dd_lang, dd_compute, num_spk,
                    sl_gap, sl_sens, sl_dur, txt_prompt],
            outputs=[txt_status, file_out]
        )
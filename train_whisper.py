import gradio as gr
import os
import torch
import sys
import torchaudio
import subprocess
import shutil
import gc 
import whisperx 
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment as AnnoteSegment

# ==========================================
# [설정] GPU 라이브러리 경로 연결 (Windows)
# ==========================================
if os.name == 'nt':
    try:
        libs_path = os.path.join(os.path.dirname(torch.__file__), 'lib')
        os.add_dll_directory(libs_path)
        os.environ['PATH'] = libs_path + ';' + os.environ['PATH']
        print(f"🚀 GPU 라이브러리 경로 연결 완료: {libs_path}")
    except Exception as e:
        print(f"⚠️ GPU 경로 연결 실패 (무시 가능): {e}")

from moviepy import VideoFileClip
from pydub import AudioSegment

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ⚠️ [중요] 여기에 본인의 Hugging Face 토큰을 입력하세요!
HF_TOKEN = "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" 

def release_vram():
    """GPU 메모리 해제 함수"""
    gc.collect()
    torch.cuda.empty_cache()

def extract_vocals_and_bgm(input_audio_path, output_dir, high_quality, progress):
    """Demucs를 사용한 배경음/목소리 분리"""
    final_vocals_path = os.path.join(output_dir, "processed_vocals.wav")
    final_bgm_path = os.path.join(output_dir, "Background_Music.wav")

    # 이미 분리된 파일이 있으면 재사용
    if os.path.exists(final_vocals_path) and os.path.exists(final_bgm_path):
        progress(0.3, desc="🎹 [1/3] 기존 파일 사용 (Demucs 스킵)...")
        return final_vocals_path, final_bgm_path

    progress(0.1, desc="🎹 [1/3] 배경음/목소리 분리 (Demucs)...")
    
    model_name = "htdemucs_ft" if high_quality else "htdemucs"
    shifts = "2" if high_quality else "0" 
    
    cmd = [
        sys.executable, "-m", "demucs.separate",
        "--two-stems=vocals", "-n", model_name, "--shifts", shifts, "--overlap", "0.25",      
        "-o", output_dir, "--device", "cuda" if torch.cuda.is_available() else "cpu", input_audio_path
    ]
    
    try:
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        subprocess.run(cmd, check=True, startupinfo=startupinfo)
        
        # Demucs 결과물 이동 및 정리
        filename_no_ext = os.path.splitext(os.path.basename(input_audio_path))[0]
        base_path = os.path.join(output_dir, model_name, filename_no_ext)
        vocals_source = os.path.join(base_path, "vocals.wav")
        bgm_source = os.path.join(base_path, "no_vocals.wav")
        
        if os.path.exists(final_vocals_path): os.remove(final_vocals_path)
        if os.path.exists(final_bgm_path): os.remove(final_bgm_path)

        if os.path.exists(vocals_source) and os.path.exists(bgm_source):
            shutil.move(vocals_source, final_vocals_path)
            shutil.move(bgm_source, final_bgm_path)
            return final_vocals_path, final_bgm_path
        return input_audio_path, None
    except Exception as e:
        print(f"Demucs 실패: {e}")
        return input_audio_path, None

# [필터] 짧은 구간 제거 (노이즈 필터링)
def filter_short_segments(diarization, min_duration):
    if min_duration <= 0: return diarization
    new_diarization = Annotation()
    for segment, _, label in diarization.itertracks(yield_label=True):
        if segment.duration >= min_duration:
            new_diarization[segment] = label
    return new_diarization

# [필터] 끊긴 구간 병합 (문장 이어주기)
def merge_short_gaps(diarization, gap_threshold):
    if gap_threshold <= 0: return diarization
    new_diarization = Annotation()
    speaker_segments = {}
    for segment, _, label in diarization.itertracks(yield_label=True):
        if label not in speaker_segments: speaker_segments[label] = []
        speaker_segments[label].append(segment)
    
    for label, segments in speaker_segments.items():
        if not segments: continue
        segments.sort(key=lambda x: x.start)
        merged = []
        current_seg = segments[0]
        for next_seg in segments[1:]:
            if next_seg.start - current_seg.end <= gap_threshold:
                current_seg = AnnoteSegment(current_seg.start, next_seg.end)
            else:
                merged.append(current_seg)
                current_seg = next_seg
        merged.append(current_seg)
        for seg in merged: new_diarization[seg] = label
    return new_diarization

def run_pyannote(target_wav_path, num_speakers, min_speakers, max_speakers, model_name, min_duration, merge_gap, progress):
    """Pyannote 화자 분리 실행 함수"""
    progress(0.4, desc=f"🗣️ [2/3] 화자 구분 중 ({model_name})...")
    print(f"🗣️ Pyannote 실행: {model_name}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # [핵심] 최신 버전 대응 (token 사용)
        pipeline = Pipeline.from_pretrained(model_name, token=HF_TOKEN).to(device)
        
        # [우회] torchcodec 에러 방지를 위해 torchaudio로 메모리에 로드
        waveform, sample_rate = torchaudio.load(target_wav_path)
        audio_in_memory = {"waveform": waveform, "sample_rate": sample_rate}

        inference_params = {}
        if num_speakers > 0:
            inference_params["num_speakers"] = int(num_speakers)
        if min_speakers > 0:
            inference_params["min_speakers"] = int(min_speakers)
        if max_speakers > 0:
            inference_params["max_speakers"] = int(max_speakers)

        diarization = pipeline(audio_in_memory, **inference_params)
        
        if hasattr(diarization, "speaker_diarization"): 
             diarization = diarization.speaker_diarization

        # 후처리 필터 적용
        if min_duration > 0:
            diarization = filter_short_segments(diarization, min_duration)
        if merge_gap > 0:
            diarization = merge_short_gaps(diarization, merge_gap)

        del pipeline
        del waveform
        release_vram()
        return diarization

    except Exception as e:
        print(f"❌ Pyannote 에러: {e}")
        return None

def run_whisper_combined(audio_path, diarization, high_quality, initial_prompt, progress):
    """Whisper 실행 + 화자 정보 매핑"""
    progress(0.7, desc="📜 [3/3] 통합 대본 생성 중 (WhisperX)...")
    
    whisper_model_name = "large-v3" if high_quality else "large-v2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 16 
    compute_type = "float16"

    try:
        # 1. Whisper 실행 (프롬프트 적용)
        print(f"💡 Whisper 프롬프트 적용: {initial_prompt}")
        model = whisperx.load_model(whisper_model_name, device, compute_type=compute_type, language="ko")
        audio = whisperx.load_audio(audio_path)
        
        # [핵심] 프롬프트 옵션 전달
        asr_options = {"initial_prompt": initial_prompt} if initial_prompt else {}
        
        result = model.transcribe(audio, batch_size=batch_size, asr_options=asr_options)
        
        # 2. 정밀 싱크 맞추기 (Alignment)
        align_model, metadata = whisperx.load_align_model(language_code="ko", device=device)
        if result["segments"]:
            result = whisperx.align(result["segments"], align_model, metadata, audio, device, return_char_alignments=False)
        
        # 3. 화자 매핑 (Diarization 결과와 Whisper 세그먼트 매칭)
        final_script = []
        full_text = ""
        
        for segment in result["segments"]:
            start = segment["start"]
            end = segment["end"]
            text = segment["text"].strip()
            
            try:
                # 해당 문장 구간에서 지분이 가장 높은 화자 찾기
                seg_crop = diarization.crop(AnnoteSegment(start, end))
                speaker = seg_crop.argmax()
                if not speaker: speaker = "UNKNOWN"
            except:
                speaker = "UNKNOWN"
            
            line = f"[{format_timestamp(start)} ~ {format_timestamp(end)}] {speaker}: {text}"
            final_script.append(line)
            full_text += line + "\n"

        # 결과 파일 저장
        script_path = audio_path.replace(".wav", "_conversation.txt")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(full_text)
            
        del model
        del align_model
        release_vram()
        
        return script_path, full_text

    except Exception as e:
        print(f"Whisper 통합 에러: {e}")
        return None, f"에러 발생: {e}"

def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02}:{minutes:02}:{secs:02}"

def process_pipeline(video_file, audio_file, model_sel, num_speakers, min_speakers, max_speakers, min_duration, merge_gap, rem_noise, high_quality, save_rttm, context_prompt, progress=gr.Progress()):
    # 토큰 검사
    if not HF_TOKEN or HF_TOKEN == "YOUR_HUGGING_FACE_TOKEN_HERE":
        raise gr.Error("Hugging Face 토큰이 설정되지 않았습니다.")

    current_dir = os.getcwd()
    output_dir_name = "output_results"
    output_dir = os.path.join(current_dir, output_dir_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # 입력 파일 처리 (비디오 or 오디오)
    original_wav_path = os.path.join(output_dir, "original_input.wav")
    try:
        if video_file: 
            VideoFileClip(video_file).audio.write_audiofile(original_wav_path, logger=None, codec='pcm_s16le')
        elif audio_file: 
            if hasattr(audio_file, 'name'): 
                AudioSegment.from_file(audio_file.name).export(original_wav_path, format="wav")
            else: 
                AudioSegment.from_file(audio_file).export(original_wav_path, format="wav")
        else: 
            raise gr.Error("파일이 입력되지 않았습니다.")
    except Exception as e: 
        return f"변환 실패: {e}", None, None

    # 1. 배경음 분리
    target_wav_path = original_wav_path
    if rem_noise:
        target_wav_path, _ = extract_vocals_and_bgm(original_wav_path, output_dir, high_quality, progress)
        release_vram() 

    # 2. 화자 분리 실행
    diarization = run_pyannote(target_wav_path, num_speakers, min_speakers, max_speakers, model_sel, min_duration, merge_gap, progress)
    if diarization is None: return "화자 분리 실패 (로그 확인)", None, None

    output_files = []
    
    # [옵션] 학습 데이터(RTTM) 저장 (체크 시에만 동작)
    if save_rttm:
        rttm_path = os.path.join(output_dir, "training_data.rttm")
        try:
            with open(rttm_path, "w") as f:
                diarization.write_rttm(f)
            output_files.append(rttm_path)
            print(f"💾 학습 데이터(RTTM) 저장됨: {rttm_path}")
        except Exception as e:
            print(f"RTTM 저장 실패: {e}")

    # 3. 통합 대본 생성 (프롬프트 적용)
    script_path, script_text = run_whisper_combined(target_wav_path, diarization, high_quality, context_prompt, progress)
    if script_path:
        output_files.append(script_path)

    # 결과 경로 정리 (상대 경로로 변환)
    relative_output = []
    for f in output_files:
        try:
            rel_path = os.path.relpath(f, current_dir).replace("\\", "/")
            relative_output.append(rel_path)
        except:
            relative_output.append(f.replace("\\", "/"))

    return "✅ 작업 완료!", relative_output, script_text

# ==========================================
# [UI] Gradio 인터페이스 구성
# ==========================================
with gr.Blocks(title="AI Script Generator (Ultimate)", theme=gr.themes.Base()) as demo:
    gr.Markdown("## 📝 AI 통합 대본 생성기 (Prompt Tuning + Data Saving)")
    
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Tab("비디오 파일"): 
                v_input = gr.Video()
            with gr.Tab("오디오 파일"): 
                a_input = gr.File(label="오디오 업로드", file_types=[".wav", ".mp3", ".m4a"])
            
            # 모델 선택
            model_sel = gr.Dropdown(
                choices=["pyannote/speaker-diarization-community-1", "pyannote/speaker-diarization-3.1"],
                value="pyannote/speaker-diarization-community-1",
                label="🧠 화자 분리 모델",
                info="Community-1이 최신 고성능 모델입니다."
            )

            # 튜닝 옵션
            with gr.Group():
                gr.Markdown("### 🔧 성능 튜닝 옵션")
                # [위스퍼 프롬프트]
                context_prompt = gr.Textbox(
                    label="💡 위스퍼 힌트 (프롬프트)", 
                    placeholder="예: 이재용, 삼성전자, HBM, 페이커, 티원 (콤마로 구분)",
                    info="잘 못 알아듣는 고유명사나 전문용어를 적어주세요. 인식률이 대폭 상승합니다."
                )
                with gr.Row():
                    num_spk = gr.Number(label="정확한 인원 (추천)", value=0, precision=0)
                    min_spk = gr.Number(label="최소 인원", value=0, precision=0)
                    max_spk = gr.Number(label="최대 인원", value=0, precision=0)
                
                with gr.Row():
                    min_duration = gr.Slider(0, 2.0, value=0.5, step=0.1, label="🧹 잡음 제거(초)", info="짧은 소리 무시")
                    merge_gap = gr.Slider(0, 3.0, value=0.5, step=0.1, label="🔗 끊김 방지(초)", info="말 이어주기")

            # 고급 설정
            with gr.Group():
                rem_noise = gr.Checkbox(label="🎹 배경음 분리 (Demucs)", value=True)
                high_quality = gr.Checkbox(label="💎 고품질 모드 (느림)", value=True)
                save_rttm = gr.Checkbox(label="💾 학습 데이터 저장 (.rttm)", value=False, info="나중에 모델 학습(Fine-tuning)을 위해 데이터를 모을 때 체크하세요.")
            
            btn = gr.Button("🚀 대본 생성 시작", variant="primary")
        
        with gr.Column(scale=1):
            status = gr.Textbox(label="진행 상태")
            out_file = gr.File(label="결과 파일 다운로드 (.txt, .rttm)")
            script_view = gr.Textbox(label="대화 내용 미리보기", lines=25, show_copy_button=True)

    btn.click(process_pipeline, 
              [v_input, a_input, model_sel, num_spk, min_spk, max_spk, min_duration, merge_gap, rem_noise, high_quality, save_rttm, context_prompt], 
              [status, out_file, script_view])

if __name__ == "__main__":
    demo.queue()
    demo.launch(share=True, inbrowser=True, allowed_paths=["."])
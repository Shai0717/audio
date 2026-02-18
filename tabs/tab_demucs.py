import gradio as gr
import os
from modules.utils import convert_to_wav

# extract_vocals 함수가 modules/demucs.py에 있다고 가정
try:
    from modules.demucs import extract_vocals
except ImportError:
    extract_vocals = None


def create_demucs_tab(base_dir):
    def process_demucs(media_file, progress=gr.Progress()):
        if media_file is None: return "❌ 파일 없음", None
        if extract_vocals is None: return "❌ Demucs 모듈 없음", None

        wav_path = os.path.join(base_dir, "input_demucs.wav")
        if not convert_to_wav(media_file.name, None, wav_path): return "❌ 변환 실패", None
        try:
            progress(0.2, desc="🎵 배경음 분리 중 (Demucs)...")
            # Demucs 실행
            out_paths = extract_vocals(wav_path, base_dir)
            return "✅ 분리 완료 (Vocals / Drums / Bass / Other)", out_paths
        except Exception as e:
            return f"❌ 에러: {e}", None

    with gr.TabItem("🎵 배경음 분리"):
        with gr.Row():
            # [좌측] 파일 및 실행
            with gr.Column(scale=1):
                gr.Markdown("### 📂 파일 업로드")
                media_in = gr.File(label="음악/영상 파일", file_types=["audio", "video"], height=120)
                gr.Markdown("---")
                btn_run = gr.Button("🎵 배경음 분리 시작", variant="primary")

                gr.Markdown("### 📊 결과 확인")
                stat_run = gr.Textbox(label="진행 상태", lines=1)

            # [우측] 결과물 목록
            with gr.Column(scale=1):
                gr.Markdown("### 📂 분리된 파일 목록")
                files_out = gr.File(label="다운로드 (Vocals, MR 등)")

        btn_run.click(process_demucs, [media_in], [stat_run, files_out])
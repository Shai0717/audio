import gradio as gr
import os
from modules.utils import convert_to_wav
from modules.diarization import run_diarization
from modules.exporter import split_and_save_speakers


def create_diarization_tab(base_dir, hf_token):
    def process_diar(media_file, m_diar, num_s, min_s, max_s, gap, sens, dur, save_rttm, progress=gr.Progress()):
        if media_file is None: return "❌ 파일 없음", None

        # 작업 경로 설정
        wav_path = os.path.join(base_dir, "input_diar.wav")
        if not convert_to_wav(media_file.name, None, wav_path): return "❌ 변환 실패", None

        results_files = []

        try:
            # 1. 화자 분리 실행
            progress(0.4, desc="🗣️ AI가 화자를 구분하는 중...")

            ns_val = int(num_s) if num_s > 0 else None
            min_val = int(min_s) if min_s > 0 else None
            max_val = int(max_s) if max_s > 0 else None

            diarization = run_diarization(
                wav_path, hf_token,
                num_speakers=ns_val,
                min_speakers=min_val,
                max_speakers=max_val,
                model_name=m_diar,
                min_duration=dur,
                gap=gap,
                sensitivity=sens,
                progress=progress
            )

            # 2. 화자별 오디오 파일 생성
            progress(0.7, desc="✂️ 화자별로 오디오 자르는 중...")
            split_and_save_speakers(wav_path, diarization, base_dir, progress)

            for root, dirs, files in os.walk(base_dir):
                for file in files:
                    if file.endswith(".wav") and "SPEAKER" in root:
                        results_files.append(os.path.join(root, file))

            # 3. [수정됨] RTTM 저장 로직 개선
            if save_rttm:
                # 파일명(ID) 생성: input_diar.wav -> input_diar
                # (중요: 편집기에서 이 ID를 기준으로 매칭함)
                file_id = os.path.splitext(os.path.basename(wav_path))[0]

                # RTTM 내부에 기록될 파일 ID 강제 지정
                diarization.uri = file_id

                # 파일명도 "오디오명.rttm"으로 저장 (editor.py가 이걸 찾음)
                r_path = os.path.join(base_dir, f"{file_id}.rttm")

                with open(r_path, "w") as f:
                    diarization.write_rttm(f)

                results_files.append(r_path)
                status_msg = f"✅ 완료: 오디오 추출됨 + RTTM 저장됨 ({os.path.basename(r_path)})"
            else:
                status_msg = f"✅ 완료: 오디오 {len(results_files)}개 추출됨"

            return status_msg, results_files

        except Exception as e:
            return f"❌ 에러 발생: {e}", None

    # UI 구성 (기존 유지)
    with gr.TabItem("🗣️ 화자 분리"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📂 파일 업로드")
                media_in = gr.File(label="오디오/영상 파일", file_types=["audio", "video"], height=120)
                gr.Markdown("---")
                gr.Markdown("### ⚙️ 설정")
                m_sel = gr.Dropdown(
                    ["pyannote/speaker-diarization-community-1", "pyannote/speaker-diarization-3.1"],
                    value="pyannote/speaker-diarization-community-1",
                    label="AI 모델"
                )
                save_rttm_chk = gr.Checkbox(label="💾 학습 데이터(.rttm) 파일도 같이 저장", value=True)
                btn_run = gr.Button("🗣️ 화자 분리 및 추출 시작", variant="primary")
                gr.Markdown("### 📊 상태")
                stat_run = gr.Textbox(label="진행 상태", lines=1)

            with gr.Column(scale=1):
                gr.Markdown("### 🛠️ 상세 설정")
                with gr.Accordion("설정 열기", open=True):
                    with gr.Row():
                        num_s = gr.Number(label="고정 인원", value=0)
                        min_s = gr.Number(label="최소", value=0)
                        max_s = gr.Number(label="최대", value=0)
                    gap_s = gr.Slider(0, 3, 0.0, step=0.1, label="Gap")
                    sens_s = gr.Slider(0, 1, 0.7, step=0.1, label="Sensitivity")
                    dur_s = gr.Slider(0, 2, 0.3, step=0.1, label="Min Duration")

                gr.Markdown("### 📂 결과 파일")
                file_out = gr.File(label="추출된 파일 다운로드", interactive=False)

        btn_run.click(
            process_diar,
            [media_in, m_sel, num_s, min_s, max_s, gap_s, sens_s, dur_s, save_rttm_chk],
            [stat_run, file_out]
        )
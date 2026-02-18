import os
from dotenv import load_dotenv

# 1. .env 파일 로드 (가장 먼저 실행되어야 함)
# run.bat에서 저장한 HUGGINGFACE_TOKEN을 환경변수로 불러옵니다.
load_dotenv()

import gradio as gr
import warnings
from modules.utils import setup_env

# 탭 모듈 임포트
from tabs.tab_analysis import create_analysis_tab
from tabs.tab_demucs import create_demucs_tab
from tabs.tab_diarization import create_diarization_tab
from tabs.tab_whisper import create_whisper_tab
from tabs.tab_editor import create_editor_tab

warnings.filterwarnings("ignore")
setup_env()

# 2. 환경변수에서 토큰 가져오기 (없으면 None)
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

# 토큰 경고 메시지 (선택 사항)
if not HF_TOKEN:
    print("⚠️ 경고: Hugging Face 토큰을 찾을 수 없습니다. run.bat을 통해 실행하거나 .env 파일을 확인해주세요.")

BASE_DIR = os.path.join(os.getcwd(), "output_speakers")
os.makedirs(BASE_DIR, exist_ok=True)

# 🎨 UI 스타일 (버튼 중앙 정렬, 표 높이 등)
custom_css = """
.gradio-container { max_width: 95% !important; padding-left: 20px !important; padding-right: 20px !important; }
footer { display: none !important; }
#data_table .wrap { max_height: 850px !important; min_height: 600px !important; overflow-y: auto !important; }
#data_table tbody td { white-space: normal !important; word-break: break-word !important; vertical-align: top; font-size: 13px !important; min-width: 80px !important; }
#data_table thead th { white-space: nowrap !important; min-width: 60px !important; }
#compact_audio .icon-button, #compact_audio .download, #compact_audio .label { display: none !important; }
#full_audio .icon-button, #full_audio .label { display: none !important; }
.v-align { display: flex !important; align-items: center !important; gap: 10px !important; }
"""

with gr.Blocks(title="AI Audio Editor Pro", css=custom_css) as demo:
    with gr.Tabs():
        create_analysis_tab(BASE_DIR, HF_TOKEN)    # 1. 통합 분석
        create_demucs_tab(BASE_DIR)                # 2. 배경음 분리
        create_diarization_tab(BASE_DIR, HF_TOKEN) # 3. 화자 분리
        create_whisper_tab(BASE_DIR)               # 4. 위시퍼X
        create_editor_tab(BASE_DIR)                # 5. 편집

if __name__ == "__main__":
    demo.queue().launch(share=True, inbrowser=True)
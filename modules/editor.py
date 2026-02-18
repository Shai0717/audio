import os
import pandas as pd
import json
import soundfile as sf
import numpy as np
from datetime import datetime
import shutil


# =============================================================================
# 🛠️ 파일 관리 및 로드 (최적화: output_speakers 폴더만 검색)
# =============================================================================
def list_history_files(base_dir):
    """
    전체 폴더가 아니라, 오직 'output_speakers' 폴더 내부만 검색합니다.
    (로딩 속도 0.1초, 멈춤 현상 해결)
    """
    json_files = []

    # 검색 대상 폴더를 'output_speakers'로 고정
    target_dir = os.path.join(base_dir, "output_speakers")

    # 폴더가 없으면 빈 리스트 반환
    if not os.path.exists(target_dir):
        return []

    # target_dir 안쪽만 재귀 탐색
    try:
        for root, dirs, files in os.walk(target_dir):
            for file in files:
                if file.endswith(".json") and "_analyzed" in file:
                    full_path = os.path.join(root, file)
                    # base_dir 기준 상대 경로로 변환 (예: output_speakers/Project_.../data.json)
                    rel_path = os.path.relpath(full_path, base_dir)
                    json_files.append(rel_path)
    except Exception as e:
        print(f"검색 오류: {e}")

    # 최신 수정일 순으로 정렬
    try:
        json_files.sort(key=lambda x: os.path.getmtime(os.path.join(base_dir, x)), reverse=True)
    except:
        pass

    return json_files


def load_data(file_rel_path, base_dir):
    """JSON 파일을 로드하고 오디오를 자동으로 연결합니다."""
    if not file_rel_path:
        return None, "❌ 파일을 선택해주세요.", None, None

    json_path = os.path.join(base_dir, file_rel_path)
    if not os.path.exists(json_path):
        return None, "❌ 파일을 찾을 수 없습니다.", None, None

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        df = pd.DataFrame(data['segments'])

        # 오디오 경로 찾기
        audio_path = data.get('audio_path', None)

        # 1. JSON에 적힌 경로가 없거나 파일이 이동된 경우 재탐색
        if not audio_path or not os.path.exists(audio_path):
            project_dir = os.path.dirname(json_path)
            found = False
            # 같은 폴더 내 WAV 검색
            if os.path.exists(project_dir):
                for f in os.listdir(project_dir):
                    if f.lower().endswith(".wav") and "seg_" not in f:
                        audio_path = os.path.join(project_dir, f)
                        found = True
                        break

            if not found:
                return df, f"⚠️ 데이터 로드됨 (오디오 없음)\n({os.path.dirname(file_rel_path)})", None, json_path

        return df, f"✅ 로드 완료: {os.path.basename(file_rel_path)}", audio_path, json_path

    except Exception as e:
        return None, f"❌ 로드 오류: {e}", None, None


def save_final_data(df, audio_path, json_path):
    """수정된 내용을 저장합니다."""
    if df is None or not json_path: return "저장할 데이터가 없습니다."
    try:
        data = {
            "audio_path": audio_path,
            "segments": df.to_dict(orient="records")
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        return f"💾 저장 완료 ({datetime.now().strftime('%H:%M:%S')})"
    except Exception as e:
        return f"❌ 저장 실패: {e}"


# =============================================================================
# ✂️ 편집 기능 (기존 유지)
# =============================================================================
def get_segment_audio(idx, df, audio_path):
    if not audio_path or not os.path.exists(audio_path): return None
    try:
        row = df.iloc[idx]
        start, end = float(row['start']), float(row['end'])

        with sf.SoundFile(audio_path) as f:
            sr = f.samplerate
            start_frame = int(start * sr)
            frames = int((end - start) * sr)
            if frames < 1: frames = 1
            f.seek(start_frame)
            data = f.read(frames)

        temp_dir = os.path.join(os.path.dirname(audio_path), "temp_edit")
        os.makedirs(temp_dir, exist_ok=True)
        out_path = os.path.join(temp_dir, f"seg_{idx}.wav")
        sf.write(out_path, data, sr)
        return out_path
    except:
        return None


def update_record(df, idx, spk, txt, start, end):
    if df is None: return df, "데이터 없음"
    df.at[idx, 'speaker'] = spk
    df.at[idx, 'text'] = txt
    df.at[idx, 'start'] = float(start)
    df.at[idx, 'end'] = float(end)
    return df, f"✅ 수정 완료 ({idx})"


def merge_segments(df, idx):
    if df is None or idx >= len(df) - 1: return df, "병합 불가"
    df.at[idx, 'end'] = df.iloc[idx + 1]['end']
    df.at[idx, 'text'] = str(df.iloc[idx]['text']).strip() + " " + str(df.iloc[idx + 1]['text']).strip()
    df = df.drop(idx + 1).reset_index(drop=True)
    return df, "🔗 병합 완료"


def add_segment(df, start, end, spk, txt):
    if df is None: return df, "데이터 없음"
    new_row = {'start': float(start), 'end': float(end), 'speaker': spk, 'text': txt}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df = df.sort_values(by='start').reset_index(drop=True)
    return df, "➕ 추가 완료"


def delete_segment(df, idx):
    if df is None: return df, "데이터 없음"
    df = df.drop(idx).reset_index(drop=True)
    return df, "🗑️ 삭제 완료"


def split_segment(df, idx, split_time, method):
    if df is None: return df, "데이터 없음"
    row = df.iloc[idx]
    orig_start, orig_end = float(row['start']), float(row['end'])
    real_split = orig_start + split_time

    if not (orig_start < real_split < orig_end): return df, "❌ 범위 오류"

    txt = str(row['text'])
    txt1, txt2 = txt, txt

    if method == "자동 분할 (비율)":
        ratio = split_time / (orig_end - orig_start)
        idx_char = int(len(txt) * ratio)
        txt1, txt2 = txt[:idx_char], txt[idx_char:]
    elif method == "앞만 남기기":
        txt2 = ""
    elif method == "뒤만 남기기":
        txt1 = ""

    df.at[idx, 'end'] = real_split
    df.at[idx, 'text'] = txt1

    new_row = row.copy()
    new_row['start'] = real_split
    new_row['end'] = orig_end
    new_row['text'] = txt2

    df = pd.concat([df.iloc[:idx + 1], pd.DataFrame([new_row]), df.iloc[idx + 1:]]).reset_index(drop=True)
    return df, "✂️ 분할 완료"


# =============================================================================
# ↩️ Undo / Redo
# =============================================================================
def process_undo(df, undo_stack, redo_stack):
    if not undo_stack: return df, "⚠️ Undo 불가", undo_stack, redo_stack
    redo_stack.append(df.copy(deep=True))
    return undo_stack.pop(), "↩️ 실행 취소됨", undo_stack, redo_stack


def process_redo(df, undo_stack, redo_stack):
    if not redo_stack: return df, "⚠️ Redo 불가", undo_stack, redo_stack
    undo_stack.append(df.copy(deep=True))
    return redo_stack.pop(), "↪️ 다시 실행됨", undo_stack, redo_stack


# =============================================================================
# 📤 Export (자막 내보내기)
# =============================================================================
def fmt_time(s):
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{int(h):02}:{int(m):02}:{int(s):02},{int((s % 1) * 1000):03}"


def export_current_speaker_audio(df, audio_path, base_dir):
    if df is None or not audio_path: return [], "데이터 없음"
    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        project_dir = os.path.dirname(audio_path)
        export_dir = os.path.join(project_dir, f"Export_{ts}")
        os.makedirs(export_dir, exist_ok=True)

        y, sr = sf.read(audio_path)
        if len(y.shape) > 1: y = y[:, 0]

        files = []
        # 통합 자막
        full_srt = os.path.join(export_dir, "Full_Script.srt")
        with open(full_srt, "w", encoding="utf-8") as f:
            for i, row in enumerate(df.itertuples(), 1):
                f.write(f"{i}\n{fmt_time(row.start)} --> {fmt_time(row.end)}\n[{row.speaker}] {row.text}\n\n")
        files.append(full_srt)

        # 화자별 자막 및 오디오
        for spk in df['speaker'].unique():
            spk_df = df[df['speaker'] == spk]
            spk_dir = os.path.join(export_dir, spk)
            os.makedirs(spk_dir, exist_ok=True)

            srt_content = ""
            for i, row in enumerate(spk_df.itertuples(), 1):
                start_frame = int(row.start * sr)
                end_frame = int(row.end * sr)
                sf.write(os.path.join(spk_dir, f"{i:03d}_{row.start:.2f}.wav"), y[start_frame:end_frame], sr)
                srt_content += f"{i}\n{fmt_time(row.start)} --> {fmt_time(row.end)}\n{row.text}\n\n"

            srt_path = os.path.join(export_dir, f"{spk}.srt")
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(srt_content)
            files.append(srt_path)

        return files, f"✅ 완료: {export_dir}"
    except Exception as e:
        return [], f"❌ 오류: {e}"
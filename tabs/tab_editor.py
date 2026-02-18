import gradio as gr
import os
import soundfile as sf
import plotly.graph_objects as go
import numpy as np
from modules.editor import (
    load_data, get_segment_audio, update_record, save_final_data,
    split_segment, export_current_speaker_audio, list_history_files,
    process_undo, process_redo, delete_segment, add_segment, merge_segments
)

# =============================================================================
# ⌨️ 단축키 JS (안전 로딩)
# =============================================================================
shortcut_js = """
function setupShortcuts() {
    console.log("Setting up shortcuts...");
    const keyMap = [
        { btnId: 'btn_upd',   inputId: 'hk_upd' },
        { btnId: 'btn_merge', inputId: 'hk_merge' },
        { btnId: 'btn_add',   inputId: 'hk_add' },
        { btnId: 'btn_del',   inputId: 'hk_del' },
        { btnId: 'btn_split', inputId: 'hk_split' },
        { btnId: 'btn_undo',  inputId: 'hk_undo' },
        { btnId: 'btn_redo',  inputId: 'hk_redo' },
        { btnId: 'btn_save',  inputId: 'hk_save' }
    ];

    function parseShortcut(str) {
        if (!str) return null;
        const parts = str.toLowerCase().split('+').map(s => s.trim());
        return {
            ctrl: parts.includes('ctrl'), shift: parts.includes('shift'),
            alt: parts.includes('alt'), meta: parts.includes('win') || parts.includes('cmd'),
            key: parts.find(p => !['ctrl', 'shift', 'alt', 'win', 'cmd'].includes(p))
        };
    }

    if (window.editorKeyHandler) {
        document.removeEventListener('keydown', window.editorKeyHandler);
    }

    window.editorKeyHandler = (e) => {
        const activeEl = document.activeElement;
        if (activeEl && (activeEl.tagName === 'INPUT' || activeEl.tagName === 'TEXTAREA')) return;

        keyMap.forEach(action => {
            const wrapper = document.getElementById(action.inputId);
            if (!wrapper) return;
            const inputEl = wrapper.querySelector('textarea') || wrapper.querySelector('input');
            if (!inputEl || !inputEl.value) return;

            const sc = parseShortcut(inputEl.value);
            if (!sc || !sc.key) return;

            if (e.ctrlKey !== sc.ctrl) return;
            if (e.shiftKey !== sc.shift) return;
            if (e.altKey !== sc.alt) return;
            if (e.key.toLowerCase() !== sc.key) return;

            e.preventDefault();
            e.stopPropagation();
            const btn = document.getElementById(action.btnId);
            if (btn) btn.click();
        });
    };

    document.addEventListener('keydown', window.editorKeyHandler);
}
// 안전하게 로딩 대기 후 실행
setTimeout(setupShortcuts, 1000);
"""


def draw_interactive_waveform(audio_path):
    if not audio_path or not os.path.exists(audio_path):
        return go.Figure().update_layout(xaxis={'visible': False}, yaxis={'visible': False})
    try:
        with sf.SoundFile(audio_path) as f:
            sr = f.samplerate
            data = f.read(dtype='float32')
            if len(data.shape) > 1: data = data[:, 0]

        max_val = np.max(np.abs(data))
        if max_val > 0: data = data / max_val
        step = max(1, len(data) // 1000)
        plot_data = data[::step]

        fig = go.Figure(go.Scattergl(y=plot_data, mode='lines', line=dict(color='#2563EB', width=1)))
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=150,
                          xaxis=dict(visible=False), yaxis=dict(visible=False),
                          plot_bgcolor='white')
        return fig
    except:
        return go.Figure()


def create_editor_tab(base_dir):
    state_undo = gr.State([])
    state_redo = gr.State([])
    state_audio_p = gr.State()
    state_json_p = gr.State()
    sel_idx = gr.State()

    with gr.TabItem("✏️ 편집"):
        with gr.Row():
            # [Left]
            with gr.Column(scale=1):
                gr.Markdown("### 🛠️ 편집 도구")
                with gr.Row(variant="compact"):
                    edit_spk = gr.Dropdown(["SPEAKER_00", "SPEAKER_01", "UNKNOWN"], show_label=False,
                                           allow_custom_value=True, scale=3)
                    btn_upd = gr.Button("✅", variant="primary", scale=1, elem_id="btn_upd")
                    btn_merge = gr.Button("🔗", variant="secondary", scale=1, elem_id="btn_merge")
                    btn_add = gr.Button("➕", variant="secondary", scale=1, elem_id="btn_add")
                    btn_del = gr.Button("🗑️", variant="stop", scale=1, elem_id="btn_del")

                edit_txt = gr.Textbox(show_label=False, placeholder="텍스트 수정", lines=4)

                with gr.Row(variant="compact"):
                    e_start = gr.Number(label="Start", precision=3)
                    e_end = gr.Number(label="End", precision=3)

                seg_play = gr.Audio(elem_id="compact_audio", show_label=False, autoplay=True)

                with gr.Group():
                    gr.Markdown("#### ✂️ 자르기")
                    with gr.Row(variant="compact"):
                        split_s = gr.Slider(0, 5, 0, step=0.1, label="위치(+초)")
                        split_method = gr.Dropdown(["복제 (기본)", "비율 분할"], value="복제 (기본)", show_label=False)
                        btn_split = gr.Button("Cut", variant="stop", elem_id="btn_split")

                with gr.Row():
                    btn_undo = gr.Button("↩️ Undo", elem_id="btn_undo")
                    btn_redo = gr.Button("↪️ Redo", elem_id="btn_redo")

                wave_plt = gr.Plot(show_label=False)

            # [Right]
            with gr.Column(scale=1):
                # [수정됨] height 옵션 제거
                data_tbl = gr.Dataframe(headers=["start", "end", "speaker", "text"], interactive=False,
                                        elem_id="data_table")

                with gr.Row(variant="compact"):
                    btn_save = gr.Button("💾 저장", elem_id="btn_save")
                    btn_exp = gr.Button("📤 Export", elem_id="btn_exp")

                with gr.Accordion("📂 프로젝트", open=True):
                    with gr.Row():
                        # 초기 choices 비움 (렉 방지)
                        history_drop = gr.Dropdown(show_label=False, scale=3)
                        btn_load = gr.Button("📥 열기", variant="primary", scale=1)
                        btn_ref = gr.Button("🔄 목록갱신", scale=1)

                with gr.Accordion("⌨️ 단축키 설정", open=False):
                    with gr.Row():
                        hk_upd = gr.Textbox(value="Ctrl+Alt+S", label="수정", elem_id="hk_upd")
                        hk_save = gr.Textbox(value="Ctrl+S", label="저장", elem_id="hk_save")
                    with gr.Row():
                        hk_undo = gr.Textbox(value="Ctrl+Z", label="Undo", elem_id="hk_undo")
                        hk_redo = gr.Textbox(value="Ctrl+Shift+Z", label="Redo", elem_id="hk_redo")
                    # 숨겨진 ID
                    hk_merge = gr.Textbox(value="Ctrl+E", visible=False, elem_id="hk_merge")
                    hk_add = gr.Textbox(value="Ctrl+Shift+S", visible=False, elem_id="hk_add")
                    hk_del = gr.Textbox(value="Delete", visible=False, elem_id="hk_del")
                    hk_split = gr.Textbox(value="Ctrl+K", visible=False, elem_id="hk_split")

                    btn_hk_apply = gr.Button("단축키 적용")

                stat_edit = gr.Textbox(show_label=False, interactive=False)
                edit_files = gr.File(show_label=False)

    # --- Events ---
    btn_hk_apply.click(None, None, None, js=shortcut_js)
    btn_load.click(None, None, None, js=shortcut_js)

    btn_ref.click(lambda: gr.update(choices=list_history_files(base_dir)), outputs=history_drop)

    def load_wrap(f):
        df, msg, ap, jp = load_data(f, base_dir)
        spks = ["SPEAKER_00", "SPEAKER_01"]
        if df is not None:
            spks = sorted(list(set(spks + df['speaker'].unique().tolist())))
        return df, msg, ap, jp, gr.update(choices=spks), [], []

    btn_load.click(load_wrap, history_drop,
                   [data_tbl, stat_edit, state_audio_p, state_json_p, edit_spk, state_undo, state_redo])

    def on_sel(evt: gr.SelectData, df, ap):
        if not ap: return [None] * 8
        idx = evt.index[0]
        row = df.iloc[idx]
        dur = row['end'] - row['start']
        seg = get_segment_audio(idx, df, ap)
        fig = draw_interactive_waveform(seg)
        return idx, row['speaker'], row['text'], row['start'], row['end'], seg, fig, gr.update(maximum=dur,
                                                                                               value=dur / 2)

    data_tbl.select(on_sel, [data_tbl, state_audio_p],
                    [sel_idx, edit_spk, edit_txt, e_start, e_end, seg_play, wave_plt, split_s])

    def action(fn, *args):
        df, undo, redo = args[-3], args[-2], args[-1]
        if df is None: return df, "No Data", undo, redo
        undo.append(df.copy(deep=True))
        redo.clear()
        new_df, msg = fn(df, *args[:-3])
        return new_df, msg, undo, redo

    btn_upd.click(lambda i, s, t, st, en, d, u, r: action(update_record, i, s, t, st, en, d, u, r),
                  [sel_idx, edit_spk, edit_txt, e_start, e_end, data_tbl, state_undo, state_redo],
                  [data_tbl, stat_edit, state_undo, state_redo])

    btn_merge.click(lambda i, d, u, r: action(merge_segments, i, d, u, r),
                    [sel_idx, data_tbl, state_undo, state_redo], [data_tbl, stat_edit, state_undo, state_redo])

    btn_add.click(lambda st, en, s, t, d, u, r: action(add_segment, st, en, s, t, d, u, r),
                  [e_start, e_end, edit_spk, edit_txt, data_tbl, state_undo, state_redo],
                  [data_tbl, stat_edit, state_undo, state_redo])

    btn_del.click(lambda i, d, u, r: action(delete_segment, i, d, u, r),
                  [sel_idx, data_tbl, state_undo, state_redo], [data_tbl, stat_edit, state_undo, state_redo])

    btn_split.click(lambda i, t, m, d, u, r: action(split_segment, i, t, m, d, u, r),
                    [sel_idx, split_s, split_method, data_tbl, state_undo, state_redo],
                    [data_tbl, stat_edit, state_undo, state_redo])

    btn_undo.click(process_undo, [data_tbl, state_undo, state_redo], [data_tbl, stat_edit, state_undo, state_redo])
    btn_redo.click(process_redo, [data_tbl, state_undo, state_redo], [data_tbl, stat_edit, state_undo, state_redo])

    btn_save.click(save_final_data, [data_tbl, state_audio_p, state_json_p], stat_edit)
    btn_exp.click(export_current_speaker_audio, [data_tbl, state_audio_p], [edit_files, stat_edit])
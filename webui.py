import warnings
warnings.filterwarnings("ignore")

import os
import sys
import time
import json
import torch
import ffmpeg
import subprocess
import gradio as gr
from pydub import AudioSegment
from pyannote.audio import Pipeline
from deep_translator import GoogleTranslator

# ⚙️ CẤU HÌNH HỆ THỐNG
os.environ["HF_HOME"] = "D:\\AI_Dubbing_Project\\Models_Cache"
os.environ["CT2_CACHE_DIR"] = "D:\\AI_Dubbing_Project\\Models_Cache"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

HF_TOKEN = "" # Thay bằng token của bạn nếu cần
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOICE_LIBRARY = {"Nam": "vi-VN-NamMinhNeural", "Nữ": "vi-VN-HoaiMyNeural"}
CACHE_FILE = "project_cache.json"

# --- HÀM CÔNG CỤ LÕI ---
def format_timestamp_to_srt(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millisecs = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"

def pure_google_translate(text_goc):
    if not text_goc: return ""
    try: return GoogleTranslator(source='auto', target='vi').translate(text_goc)
    except: return text_goc

def generate_tts(text, voice, output_path):
    cmd = [sys.executable, "-m", "edge_tts", "--text", text, "--voice", voice, "--write-media", output_path]
    for _ in range(3):
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0: return 
        except: pass
        time.sleep(1)

def apply_atempo(input_path, output_path, speed_factor):
    speed_factor = max(0.5, min(speed_factor, 100.0))
    subprocess.run(["ffmpeg", "-y", "-i", input_path, "-filter:a", f"atempo={speed_factor}", output_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ==========================================
# LOGIC BƯỚC 1: QUÉT NHÂN VẬT THÔNG MINH
# ==========================================
def step1_analyze(video_file):
    if not video_file:
        return gr.update(choices=[], value=None), "⚠️ Lỗi: Vui lòng tải video lên trước!"
        
    audio_file = "extracted_audio.wav"
    try: ffmpeg.run(ffmpeg.output(ffmpeg.input(video_file), audio_file, acodec='pcm_s16le', ac=1, ar='16k'), overwrite_output=True, quiet=True)
    except: pass

    from faster_whisper import WhisperModel
    model = WhisperModel("small", device="cuda", compute_type="float16")
    segments, _ = model.transcribe(audio_file, beam_size=5)
    raw_segments = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
    del model
    torch.cuda.empty_cache()

    pipeline_dia = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN).to(torch.device(DEVICE))
    diarization = pipeline_dia(audio_file)
    del pipeline_dia
    torch.cuda.empty_cache()

    speaker_segments_map = {}
    whisper_segments = []

    for w_seg in raw_segments:
        w_start, w_end = w_seg["start"], w_seg["end"]
        overlaps = {}
        for turn, _, spk in diarization.itertracks(yield_label=True):
            overlap = max(0.0, min(w_end, turn.end) - max(w_start, turn.start))
            if overlap > 0: overlaps[spk] = overlaps.get(spk, 0) + overlap
        speaker_id = max(overlaps, key=overlaps.get) if overlaps else "SPEAKER_00"
        
        w_seg["speaker_id"] = speaker_id
        whisper_segments.append(w_seg)
        if speaker_id not in speaker_segments_map: speaker_segments_map[speaker_id] = []
        speaker_segments_map[speaker_id].append((w_start, w_end))

    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"segments": whisper_segments}, f, ensure_ascii=False, indent=4)

    orig_audio = AudioSegment.from_wav(audio_file)
    speakers_found = list(speaker_segments_map.keys())
    speakers_found.sort()
    
    for spk_id in speakers_found:
        best_seg = max(speaker_segments_map[spk_id], key=lambda x: x[1] - x[0])
        out_path = f"sample_{spk_id}.wav"
        orig_audio[int(best_seg[0]*1000) : int(best_seg[1]*1000)].export(out_path, format="wav")

    default_mapping = {spk: "Nam" for spk in speakers_found}
    html_mapping = "".join([f"<li><b>{k}</b>: Đang chờ xác nhận...</li>" for k in speakers_found])
    
    return gr.update(choices=speakers_found, value=speakers_found[0] if speakers_found else None), \
           json.dumps(default_mapping), \
           f"<ul style='color:#333; font-size:16px;'>{html_mapping}</ul>", \
           "✅ Quét thành công! Vui lòng chọn giới tính ở bảng bên dưới."

# Cập nhật Audio khi đổi người
def update_audio_player(speaker_name):
    if speaker_name and os.path.exists(f"sample_{speaker_name}.wav"):
        return f"sample_{speaker_name}.wav"
    return None

# Lưu giới tính 1 người vào Textbox ẩn và hiển thị ra HTML đẹp
def update_mapping(speaker_name, gender, current_mapping_str):
    try: mapping = json.loads(current_mapping_str)
    except: mapping = {}
    
    if speaker_name: mapping[speaker_name] = gender
    
    # Tạo giao diện HTML đẹp để show danh sách đã chọn
    html_str = "<ul style='color:#333; font-size:16px; list-style: none; padding-left: 0;'>"
    for k, v in mapping.items():
        color = "#e83e8c" if v == "Nữ" else "#007bff"
        icon = "👩" if v == "Nữ" else "👨"
        html_str += f"<li style='margin-bottom:8px; padding:8px; background:#f8f9fa; border-radius:5px; border-left: 4px solid {color};'><b>{k}</b> {icon} Đã gán: <span style='color:{color}; font-weight:bold;'>{v}</span></li>"
    html_str += "</ul>"
    
    return json.dumps(mapping), html_str

# ==========================================
# LOGIC BƯỚC 2: TIẾN HÀNH LỒNG TIẾNG
# ==========================================
def step2_dubbing(video_file, vol, mapping_str):
    if not os.path.exists(CACHE_FILE):
        return None, None, "⚠️ Lỗi: Chưa phân tích video!"
        
    try: gender_map = json.loads(mapping_str)
    except: gender_map = {}

    audio_file = "extracted_audio.wav"
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        whisper_segments = json.load(f)["segments"]

    orig_audio = AudioSegment.from_wav(audio_file)
    if vol <= 0.0: final_mix = AudioSegment.silent(duration=len(orig_audio))
    else:
        import math
        final_mix = orig_audio + (20 * math.log10(max(vol, 0.01)))

    master_srt_content = ""

    for i, w_seg in enumerate(whisper_segments):
        temp_mp3 = f"temp_tts_{i}.mp3"
        temp_wav = f"temp_tts_{i}.wav"
        temp_synced = f"temp_synced_{i}.wav"
        try:
            w_start, w_end = w_seg["start"], w_seg["end"]
            target_duration = max(0.1, w_end - w_start)
            text_goc = w_seg["text"].strip()
            if not text_goc: continue 
            
            speaker_id = w_seg.get("speaker_id", "SPEAKER_00")
            text_dich = pure_google_translate(text_goc)
            if not text_dich: continue

            srt_start = format_timestamp_to_srt(w_start)
            srt_end = format_timestamp_to_srt(w_end)
            master_srt_content += f"{i+1}\n{srt_start} --> {srt_end}\n{text_dich}\n\n"

            gioi_tinh = gender_map.get(speaker_id, "Nam") 
            tts_voice = VOICE_LIBRARY[gioi_tinh]

            generate_tts(text_dich, tts_voice, temp_mp3)
            if not os.path.exists(temp_mp3): continue
            
            AudioSegment.from_file(temp_mp3).export(temp_wav, format="wav")
            audio_to_sync = AudioSegment.from_wav(temp_wav)
            
            speed_ratio = (max(0.1, len(audio_to_sync) / 1000.0)) / target_duration
            if speed_ratio > 1.25:
                apply_atempo(temp_wav, temp_synced, min(speed_ratio, 1.4))
                synced_segment = AudioSegment.from_wav(temp_synced)
            elif speed_ratio < 0.9:
                synced_segment = audio_to_sync + AudioSegment.silent(duration=int((target_duration - (len(audio_to_sync)/1000.0)) * 1000))
            else:
                synced_segment = audio_to_sync

            synced_segment += 3  
            insert_pos = int(w_start * 1000)
            if insert_pos + len(synced_segment) > len(final_mix):
                final_mix += AudioSegment.silent(duration=(insert_pos + len(synced_segment) - len(final_mix)))
            
            final_mix = final_mix.overlay(synced_segment, position=insert_pos)
            
        except: pass
        finally:
            for f in [temp_mp3, temp_wav, temp_synced]:
                if os.path.exists(f): 
                    try: os.remove(f)
                    except: pass

    srt_path = "FINAL_SUBTITLES.srt"
    with open(srt_path, "w", encoding="utf-8") as f: f.write(master_srt_content)
    
    output_audio = "FINAL_VOICEOVER.wav"
    final_mix.export(output_audio, format="wav")
    final_video = "FINAL_VOICEOVER_VIDEO.mp4"
    try: ffmpeg.run(ffmpeg.output(ffmpeg.input(video_file).video, ffmpeg.input(output_audio).audio, final_video, vcodec='copy', acodec='aac', strict='experimental'), overwrite_output=True, quiet=True)
    except: pass
    
    return final_video, srt_path, "🎉 Quá trình kết xuất Video hoàn tất! Sẵn sàng tải về."


# ==========================================
# 🎨 GIAO DIỆN WEBUI (SUPER CUSTOM CSS)
# ==========================================
custom_css = """
body { background-color: #f3f4f6; }
.gradio-container { max-width: 1300px !important; margin: auto; padding-top: 20px;}

/* CSS Cho Banner Hero y hệt Vizard */
.hero-banner {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 60px 20px;
    border-radius: 20px;
    color: white;
    text-align: center;
    box-shadow: 0 20px 40px -10px rgba(118,75,162,0.5);
    margin-bottom: 30px;
    position: relative;
    overflow: hidden;
}
.hero-banner h1 { font-size: 3.5rem; font-weight: 800; margin-bottom: 10px; color: #fff; text-shadow: 2px 2px 4px rgba(0,0,0,0.2); }
.hero-banner p { font-size: 1.2rem; opacity: 0.9; margin-top:0; }

/* Nút bấm Vizard Style */
.btn-grad {
    background-image: linear-gradient(to right, #FF512F 0%, #F09819 51%, #FF512F 100%) !important;
    padding: 15px 30px !important;
    text-transform: uppercase !important;
    transition: 0.5s !important;
    background-size: 200% auto !important;
    color: white !important;            
    box-shadow: 0 4px 15px 0 rgba(229, 66, 10, 0.4) !important;
    border-radius: 10px !important;
    border: none !important;
    font-weight: 800 !important;
    font-size: 16px !important;
}
.btn-grad:hover {
    background-position: right center !important; /* đổi chiều gradient */
    transform: translateY(-2px) !important;
}

.btn-blue {
    background: linear-gradient(to right, #4facfe 0%, #00f2fe 100%) !important;
    color: white !important;
    font-weight: bold !important;
    border: none !important;
}

/* Các khối panel kính mờ */
.glass-panel {
    background: rgba(255, 255, 255, 1) !important;
    border-radius: 15px !important;
    padding: 25px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05) !important;
    border: 1px solid rgba(0,0,0,0.05) !important;
}
"""

with gr.Blocks(theme=gr.themes.Base(), css=custom_css, title="Panda AI Dubbing") as app:
    
    # 🌟 HERO BANNER TRÊN CÙNG
    gr.HTML("""
    <div class="hero-banner">
        <h1>🐼 PANDA AI STUDIO</h1>
        <p>Công Nghệ Dịch & Thuyết Minh Video Đa Ngữ Tự Động 100%</p>
    </div>
    """)
    
    # Biến trạng thái ẩn để lưu Mapping Giới tính
    state_mapping = gr.Textbox(visible=False)
    
    with gr.Row():
        # 🟢 CỘT TRÁI: ĐẦU VÀO & QUÉT
        with gr.Column(scale=1, elem_classes="glass-panel"):
            gr.Markdown("### 📥 BƯỚC 1: Tải Video Lên")
            video_input = gr.Video(label="Kéo thả video vào đây")
            btn_step1 = gr.Button("🔍 1. QUÉT & TÁCH NHÂN VẬT", elem_classes="btn-grad")
            
            gr.HTML("<hr style='margin: 20px 0;'>")
            
            gr.Markdown("### 🎧 BƯỚC 2: Chọn Giới Tính (Vô hạn người)")
            gr.Markdown("*Chọn tên người trong danh sách, nghe thử và gán giới tính.*")
            
            # 💡 ĐÂY LÀ CHÌA KHÓA CHO SỰ GỌN GÀNG: Dùng Dropdown
            with gr.Row():
                speaker_dropdown = gr.Dropdown(choices=[], label="👥 Chọn Nhân Vật", scale=2)
                gender_radio = gr.Radio(["Nam", "Nữ"], value="Nam", label="Gán Giới tính", scale=1)
            
            audio_player = gr.Audio(label="Bấm để nghe giọng người này", interactive=False)
            btn_save_gender = gr.Button("💾 Cập nhật giới tính cho người này", elem_classes="btn-blue")
            
        # 🔵 CỘT PHẢI: QUẢN LÝ & XUẤT THÀNH PHẨM
        with gr.Column(scale=1, elem_classes="glass-panel"):
            gr.Markdown("### 📋 Danh sách Phân vai của bạn")
            # Nơi hiển thị danh sách giao diện HTML cho đẹp
            html_mapping_display = gr.HTML("<p style='color:#888;'>Chưa có dữ liệu. Vui lòng quét video trước.</p>")
            
            gr.HTML("<hr style='margin: 20px 0;'>")
            
            gr.Markdown("### 🎬 BƯỚC 3: Kết xuất Video")
            vol_slider = gr.Slider(minimum=0.0, maximum=1.0, value=0.3, step=0.1, label="Âm lượng Tiếng Gốc nền (0.3 là đẹp nhất)")
            btn_step2 = gr.Button("🚀 3. TẠO VIDEO THUYẾT MINH", elem_classes="btn-grad")
            
            status_text = gr.Textbox(label="Trạng thái hệ thống", interactive=False)
            
            with gr.Row():
                video_output = gr.Video(label="✨ Video Thành Phẩm")
                srt_output = gr.File(label="📄 Tải Phụ đề (SRT)")

    # ==========================
    # KẾT NỐI SỰ KIỆN (EVENTS)
    # ==========================
    
    # 1. Bấm Quét Video
    btn_step1.click(
        fn=step1_analyze,
        inputs=[video_input],
        outputs=[speaker_dropdown, state_mapping, html_mapping_display, status_text]
    )
    
    # 2. Đổi người trong Dropdown -> Đổi Audio
    speaker_dropdown.change(
        fn=update_audio_player, 
        inputs=[speaker_dropdown], 
        outputs=[audio_player]
    )
    
    # 3. Bấm Lưu Giới Tính -> Cập nhật Textbox Ẩn và vẽ lại HTML hiển thị
    btn_save_gender.click(
        fn=update_mapping, 
        inputs=[speaker_dropdown, gender_radio, state_mapping], 
        outputs=[state_mapping, html_mapping_display]
    )
    
    # 4. Bấm Lồng Tiếng
    btn_step2.click(
        fn=step2_dubbing,
        inputs=[video_input, vol_slider, state_mapping],
        outputs=[video_output, srt_output, status_text]
    )

if __name__ == "__main__":
    print("Khởi động Máy chủ WebUI V10 (Bản siêu Giao diện)...")
    app.launch(inbrowser=True)
import warnings
warnings.filterwarnings("ignore")

import os
import sys
import time
import json
import torch
import ffmpeg
import subprocess
from dotenv import load_dotenv
from supabase import create_client, Client
from pydub import AudioSegment
from pyannote.audio import Pipeline
from deep_translator import GoogleTranslator
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import Header

# ==========================================
# 1. KHỞI TẠO HỆ THỐNG & KẾT NỐI DATABASE
# ==========================================
os.environ["HF_HOME"] = "D:\\AI_Dubbing_Project\\Models_Cache"
os.environ["CT2_CACHE_DIR"] = "D:\\AI_Dubbing_Project\\Models_Cache"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

HF_TOKEN = ""
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOICE_LIBRARY = {"Nam": "vi-VN-NamMinhNeural", "Nữ": "vi-VN-HoaiMyNeural"}
CACHE_FILE = "project_cache.json"

# Tạo thư mục chứa file âm thanh mẫu cho Frontend gọi
os.makedirs("samples", exist_ok=True)

load_dotenv()
supabase_url = os.environ.get("SUPABASE_URL")
supabase_key = os.environ.get("SUPABASE_KEY")
try:
    supabase: Client = create_client(supabase_url, supabase_key)
    print("✅ Đã kết nối thành công với Database Supabase!")
except Exception as e:
    print(f"⚠️ Lỗi kết nối Supabase: {e}")

app = FastAPI(title="Panda AI API Gateway", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# Cấp quyền cho Frontend truy cập vào thư mục samples
app.mount("/samples", StaticFiles(directory="samples"), name="samples")

# --- CÁC HÀM LÕI AI ---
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
# 🌐 API 1: QUÉT NHÂN VẬT & TẠO DỰ ÁN MỚI
# ==========================================
@app.post("/api/scan-video")
async def api_scan_video(video: UploadFile = File(...)):
    print(f"📥 Đang nhận video: {video.filename}")
    
    db_response = supabase.table("projects").insert({"title": video.filename, "status": "pending"}).execute()
    project_id = db_response.data[0]['id']
    
    video_path = f"temp_{video.filename}"
    with open(video_path, "wb") as buffer: buffer.write(await video.read())

    audio_path = "extracted_audio.wav"
    try: ffmpeg.run(ffmpeg.output(ffmpeg.input(video_path), audio_path, acodec='pcm_s16le', ac=1, ar='16k'), overwrite_output=True, quiet=True)
    except: pass

    from faster_whisper import WhisperModel
    model = WhisperModel("small", device="cuda", compute_type="float16")
    segments, _ = model.transcribe(audio_path, beam_size=5)
    raw_segments = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
    del model
    torch.cuda.empty_cache()

    pipeline_dia = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN).to(torch.device(DEVICE))
    diarization = pipeline_dia(audio_path)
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

    # Cắt file âm thanh mẫu lưu vào thư mục samples
    orig_audio = AudioSegment.from_wav(audio_path)
    speakers_found = list(speaker_segments_map.keys())
    speakers_found.sort()
    
    for spk_id in speakers_found:
        best_seg = max(speaker_segments_map[spk_id], key=lambda x: x[1] - x[0])
        out_path = f"samples/sample_{spk_id}.wav"
        orig_audio[int(best_seg[0]*1000) : int(best_seg[1]*1000)].export(out_path, format="wav")

    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"project_id": project_id, "segments": whisper_segments, "video_path": video_path}, f, ensure_ascii=False, indent=4)

    return JSONResponse(content={
        "status": "success",
        "project_id": project_id,
        "total_speakers": len(speakers_found),
        "speakers": speakers_found
    })

# ==========================================
# 🌐 API 2: LỒNG TIẾNG & CẬP NHẬT TRẠNG THÁI
# ==========================================
@app.post("/api/dub-video")
async def api_dub_video(
    gender_mapping: str = Form(...), 
    volume: float = Form(0.3),
    authorization: str = Header(None) # 🛡️ BẮT BUỘC PHẢI CÓ TOKEN TỪ WEB GỬI LÊN
):
    # 1. KIỂM TRA ĐĂNG NHẬP
    if not authorization:
        raise HTTPException(status_code=401, detail="Bạn chưa đăng nhập!")
    
    token = authorization.replace("Bearer ", "")
    
    try:
        # Xác thực Token này có phải đồ thật không
        user_res = supabase.auth.get_user(token)
        user_id = user_res.user.id
    except Exception:
        raise HTTPException(status_code=401, detail="Phiên đăng nhập hết hạn hoặc không hợp lệ!")

    # 2. KIỂM TRA VÍ TIỀN CỦA KHÁCH
    user_data = supabase.table("users").select("credits").eq("id", user_id).execute()
    current_credits = user_data.data[0]['credits']
    
    if current_credits < 1:
        raise HTTPException(status_code=402, detail="Tài khoản của bạn đã hết Xu! Vui lòng nạp thêm.")
        
    print(f"💰 Tài khoản {user_id} đang có {current_credits} xu. Tiến hành xử lý...")

    # --- KHÚC AI XỬ LÝ (Giữ nguyên như cũ) ---
    if not os.path.exists(CACHE_FILE): raise HTTPException(status_code=400, detail="Chưa phân tích video.")
    try: gender_map = json.loads(gender_mapping)
    except: raise HTTPException(status_code=400, detail="Sai định dạng mapping")

    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cache_data = json.load(f)
        project_id = cache_data["project_id"]
        whisper_segments = cache_data["segments"]
        video_path = cache_data["video_path"]

    supabase.table("projects").update({"status": "processing", "settings": gender_map, "user_id": user_id}).eq("id", project_id).execute()

    audio_file = "extracted_audio.wav"
    orig_audio = AudioSegment.from_wav(audio_file)
    if volume <= 0.0: final_mix = AudioSegment.silent(duration=len(orig_audio))
    else:
        import math
        final_mix = orig_audio + (20 * math.log10(max(volume, 0.01)))

    for i, w_seg in enumerate(whisper_segments):
        temp_mp3, temp_wav, temp_synced = f"temp_tts_{i}.mp3", f"temp_tts_{i}.wav", f"temp_synced_{i}.wav"
        try:
            w_start, w_end = w_seg["start"], w_seg["end"]
            target_duration = max(0.1, w_end - w_start)
            text_goc = w_seg["text"].strip()
            if not text_goc: continue 
            
            speaker_id = w_seg.get("speaker_id", "SPEAKER_00")
            text_dich = pure_google_translate(text_goc)
            if not text_dich: continue

            gioi_tinh = gender_map.get(speaker_id, "Nam") 
            generate_tts(text_dich, VOICE_LIBRARY[gioi_tinh], temp_mp3)
            if not os.path.exists(temp_mp3): continue
            
            AudioSegment.from_file(temp_mp3).export(temp_wav, format="wav")
            audio_to_sync = AudioSegment.from_wav(temp_wav)
            
            speed_ratio = (max(0.1, len(audio_to_sync) / 1000.0)) / target_duration
            if speed_ratio > 1.25:
                apply_atempo(temp_wav, temp_synced, min(speed_ratio, 1.4))
                synced_segment = AudioSegment.from_wav(temp_synced)
            elif speed_ratio < 0.9:
                synced_segment = audio_to_sync + AudioSegment.silent(duration=int((target_duration - (len(audio_to_sync)/1000.0)) * 1000))
            else: synced_segment = audio_to_sync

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

    output_audio = "FINAL_VOICEOVER.wav"
    final_mix.export(output_audio, format="wav")
    final_video = "FINAL_VOICEOVER_VIDEO.mp4"
    try: ffmpeg.run(ffmpeg.output(ffmpeg.input(video_path).video, ffmpeg.input(output_audio).audio, final_video, vcodec='copy', acodec='aac', strict='experimental'), overwrite_output=True, quiet=True)
    except: pass
    
    # 3. HOÀN TẤT & TRỪ TIỀN KHÁCH HÀNG
    supabase.table("users").update({"credits": current_credits - 1}).eq("id", user_id).execute()
    supabase.table("projects").update({"status": "completed"}).eq("id", project_id).execute()
    print(f"✅ Đã xử lý xong. Vừa trừ 1 xu của user {user_id}!")

    return FileResponse(path=final_video, media_type='video/mp4', filename="Dubbed_Video.mp4")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
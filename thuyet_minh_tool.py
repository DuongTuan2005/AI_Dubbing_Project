import warnings
warnings.filterwarnings("ignore")

import os
import sys
import time
import json
import torch
import ffmpeg
import subprocess
from pydub import AudioSegment
from pyannote.audio import Pipeline
from deep_translator import GoogleTranslator

# Đẩy cache sang ổ D 
os.environ["HF_HOME"] = "D:\\AI_Dubbing_Project\\Models_Cache"
os.environ["CT2_CACHE_DIR"] = "D:\\AI_Dubbing_Project\\Models_Cache"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

HF_TOKEN = ""
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOICE_LIBRARY = {
    "Nam": "vi-VN-NamMinhNeural",  
    "Nữ": "vi-VN-HoaiMyNeural",    
}

# ⚙️ CẤU HÌNH ĐỘ DÀI KHÚC CẮT (Mặc định: 5 phút = 300 giây)
CHUNK_LENGTH_MS = 5 * 60 * 1000  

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
    for attempt in range(3):
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0: return 
        except: pass
        time.sleep(1.5)
    raise Exception("Lỗi kết nối TTS")

def apply_atempo(input_path, output_path, speed_factor):
    speed_factor = max(0.5, min(speed_factor, 100.0))
    cmd = ["ffmpeg", "-y", "-i", input_path, "-filter:a", f"atempo={speed_factor}", output_path]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def voice_over_pipeline(video_file, audio_file, original_volume=0.3):
    print(f"⏳ Tách âm thanh tổng từ {video_file}...")
    try:
        ffmpeg.run(ffmpeg.output(ffmpeg.input(video_file), audio_file, acodec='pcm_s16le', ac=1, ar='16k'), overwrite_output=True, quiet=True)
    except: pass

    # ✂️ BƯỚC CHIA ĐỂ TRỊ (CHUNKING)
    orig_full_audio = AudioSegment.from_wav(audio_file)
    total_ms = len(orig_full_audio)
    num_chunks = (total_ms // CHUNK_LENGTH_MS) + (1 if total_ms % CHUNK_LENGTH_MS > 0 else 0)
    
    print(f"\n📏 Độ dài video: {total_ms/1000:.1f}s. Hệ thống tự động chia thành {num_chunks} khúc để xử lý chống tràn RAM!")
    
    # NẠP MÔ HÌNH AI (Chỉ nạp 1 lần để chạy cho mọi khúc, cực nhanh)
    print(f"🚀 Kích hoạt Động cơ AI (Chỉ nạp 1 lần)...")
    from faster_whisper import WhisperModel
    model = WhisperModel("small", device="cuda", compute_type="float16")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN).to(torch.device(DEVICE))

    master_mixed_audio = AudioSegment.empty()
    master_srt_content = ""
    srt_index = 1

    # BẮT ĐẦU VÒNG LẶP XỬ LÝ TỪNG KHÚC
    for chunk_idx in range(num_chunks):
        start_ms = chunk_idx * CHUNK_LENGTH_MS
        end_ms = min(start_ms + CHUNK_LENGTH_MS, total_ms)
        chunk_offset_sec = start_ms / 1000.0
        
        print(f"\n" + "="*50)
        print(f"📦 ĐANG XỬ LÝ KHÚC {chunk_idx + 1}/{num_chunks} (Từ {start_ms/1000:.1f}s đến {end_ms/1000:.1f}s)")
        print("="*50)

        chunk_audio = orig_full_audio[start_ms:end_ms]
        chunk_file = f"temp_chunk_{chunk_idx}.wav"
        chunk_audio.export(chunk_file, format="wav")
        
        CACHE_FILE = f"cache_chunk_{chunk_idx}.json"
        whisper_segments = []
        speaker_gender_map = {}

        # KIỂM TRA CACHE CHO KHÚC NÀY
        if os.path.exists(CACHE_FILE):
            print("💾 Tìm thấy bản lưu tạm cho khúc này, nạp trực tiếp...")
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                whisper_segments = data["segments"]
                speaker_gender_map = data["genders"]
        else:
            print("🔍 Đang bóc kịch bản (Whisper)...")
            segments, info = model.transcribe(chunk_file, beam_size=5)
            raw_segments = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
            
            print("🔍 Đang phân tích Nhân vật (Pyannote)...")
            diarization = pipeline(chunk_file)
            
            speaker_segments_map = {}
            for w_seg in raw_segments:
                w_start, w_end = w_seg["start"], w_seg["end"]
                overlaps = {}
                for turn, _, spk in diarization.itertracks(yield_label=True):
                    overlap = max(0.0, min(w_end, turn.end) - max(w_start, turn.start))
                    if overlap > 0: overlaps[spk] = overlaps.get(spk, 0) + overlap
                speaker_id = max(overlaps, key=overlaps.get) if overlaps else "Chưa rõ"
                
                w_seg["speaker_id"] = speaker_id
                whisper_segments.append(w_seg)
                
                if speaker_id not in speaker_segments_map: speaker_segments_map[speaker_id] = []
                speaker_segments_map[speaker_id].append((w_start, w_end))

            print("🧬 Kiểm duyệt Giới tính cho khúc này...")
            for spk_id, segments_list in speaker_segments_map.items():
                if spk_id == "Chưa rõ": continue
                best_seg = max(segments_list, key=lambda x: x[1] - x[0])
                temp_ref = f"temp_gender_ref_{spk_id}.wav"
                chunk_audio[int(best_seg[0]*1000):int(best_seg[1]*1000)].export(temp_ref, format="wav")
                
                print(f"\n   👤 Nhân vật: {spk_id}")
                try: os.startfile(temp_ref)
                except: pass
                
                while True:
                    user_input = input(f"   👉 Chọn giới tính (1: Nam, 2: Nữ): ").strip()
                    if user_input in ['1', '2']:
                        gender = "Nam" if user_input == '1' else "Nữ"
                        break
                    print("   ❌ Nhập sai. Vui lòng nhập 1 hoặc 2.")
                        
                speaker_gender_map[spk_id] = gender
                if os.path.exists(temp_ref): os.remove(temp_ref)
                
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump({"segments": whisper_segments, "genders": speaker_gender_map}, f, ensure_ascii=False, indent=4)

        # XỬ LÝ ÂM LƯỢNG NỀN KHÚC NÀY
        if original_volume <= 0.0:
            chunk_mixed = AudioSegment.silent(duration=len(chunk_audio))
        else:
            import math
            chunk_mixed = chunk_audio + (20 * math.log10(max(original_volume, 0.01)))

        # DỊCH VÀ ĐỌC THUYẾT MINH KHÚC NÀY
        print("🎬 Bắt đầu lồng giọng AI...")
        for i, w_seg in enumerate(whisper_segments):
            try:
                w_start, w_end = w_seg["start"], w_seg["end"]
                text_goc = w_seg["text"].strip()
                if not text_goc: continue 
                
                speaker_id = w_seg.get("speaker_id", "Chưa rõ")
                text_dich = pure_google_translate(text_goc)
                if not text_dich: continue

                # Ghi vào SRT (Cộng dồn thời gian của khúc trước vào)
                global_start = w_start + chunk_offset_sec
                global_end = w_end + chunk_offset_sec
                srt_start = format_timestamp_to_srt(global_start)
                srt_end = format_timestamp_to_srt(global_end)
                master_srt_content += f"{srt_index}\n{srt_start} --> {srt_end}\n{text_dich}\n\n"
                srt_index += 1

                gioi_tinh = speaker_gender_map.get(speaker_id, "Nam")
                print(f"⏰ [{round(global_start, 1):5.1f}s] 🎙️ {gioi_tinh:3} | {text_dich}")
                
                temp_mp3 = f"temp_tts_{chunk_idx}_{i}.mp3"
                temp_wav = f"temp_tts_{chunk_idx}_{i}.wav"
                temp_synced = f"temp_synced_{chunk_idx}_{i}.wav"
                
                generate_tts(text_dich, VOICE_LIBRARY[gioi_tinh], temp_mp3)
                if not os.path.exists(temp_mp3): continue
                
                AudioSegment.from_file(temp_mp3).export(temp_wav, format="wav")
                audio_to_sync = AudioSegment.from_wav(temp_wav)
                
                current_duration = max(0.1, len(audio_to_sync) / 1000.0)
                target_duration = max(0.1, w_end - w_start)
                speed_ratio = current_duration / target_duration
                
                if speed_ratio > 1.25:
                    apply_atempo(temp_wav, temp_synced, min(speed_ratio, 1.4))
                    synced_segment = AudioSegment.from_wav(temp_synced)
                elif speed_ratio < 0.9:
                    synced_segment = audio_to_sync + AudioSegment.silent(duration=int((target_duration - current_duration) * 1000))
                else:
                    synced_segment = audio_to_sync

                synced_segment += 3  
                insert_pos = int(w_start * 1000)
                if insert_pos + len(synced_segment) > len(chunk_mixed):
                    chunk_mixed += AudioSegment.silent(duration=(insert_pos + len(synced_segment) - len(chunk_mixed)))
                
                chunk_mixed = chunk_mixed.overlay(synced_segment, position=insert_pos)
                
            except Exception: pass
            finally:
                for f in [temp_mp3, temp_wav, temp_synced]:
                    if os.path.exists(f): 
                        try: os.remove(f)
                        except: pass

        # Cộng dồn khúc vừa mix vào Master Audio
        master_mixed_audio += chunk_mixed
        
        # Xóa file cắt tạm
        if os.path.exists(chunk_file): os.remove(chunk_file)
        # Ép máy tính nhả RAM sau mỗi khúc
        torch.cuda.empty_cache()

    # KẾT THÚC VÒNG LẶP - XUẤT RA THÀNH PHẨM TỔNG
    print("\n" + "=" * 70)
    with open("FINAL_SUBTITLES.srt", "w", encoding="utf-8") as f:
        f.write(master_srt_content)
    print("📝 Đã xuất kịch bản phụ đề: FINAL_SUBTITLES.srt")
    
    output_audio = "FINAL_VOICEOVER.wav"
    master_mixed_audio.export(output_audio, format="wav")
    
    print("🎞️ Ghép thành Video Thành Phẩm Cuối Cùng...")
    try:
        ffmpeg.run(ffmpeg.output(ffmpeg.input(video_file).video, ffmpeg.input(output_audio).audio, "FINAL_VOICEOVER_VIDEO.mp4", vcodec='copy', acodec='aac', strict='experimental'), overwrite_output=True, quiet=True)
        print("🎉 XỬ LÝ VIDEO DÀI HOÀN TẤT: Đã lưu file FINAL_VOICEOVER_VIDEO.mp4")
    except Exception as e: print(f"   ⚠️ Lỗi chèn video ({e})")
    
    if os.path.exists(audio_file): os.remove(audio_file)

if __name__ == "__main__":
    video_path = "test_video.mp4" # BẠN CÓ THỂ THỬ VỚI VIDEO 30 PHÚT HOẶC 1 TIẾNG!
    audio_path = "extracted_audio.wav"
    GIONG_GOC_VOLUME = 0.3 
    
    if os.path.exists(video_path):
        voice_over_pipeline(video_path, audio_path, GIONG_GOC_VOLUME)
    else: 
        print(f"⚠️ Không tìm thấy file {video_path}.")
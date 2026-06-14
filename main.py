import warnings
warnings.filterwarnings("ignore")

import whisper
import ffmpeg
import os
import torch
import librosa
import subprocess
import asyncio
import edge_tts
import time
from pydub import AudioSegment
from deep_translator import GoogleTranslator
from pyannote.audio import Pipeline

# 🔑 DÁN TOKEN CỦA BẠN VÀO ĐÂY:
HF_TOKEN = ""

async def generate_tts(text, voice, output_path):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)

def extract_audio(video_path, audio_path):
    print(f"⏳ Đang tách âm thanh từ {video_path}...")
    try:
        stream = ffmpeg.input(video_path)
        stream = ffmpeg.output(stream, audio_path, acodec='pcm_s16le', ac=1, ar='16k')
        ffmpeg.run(stream, overwrite_output=True, quiet=True)
        print("✅ Tách âm thanh gốc thành công!")
    except Exception as e:
        print(f"❌ Lỗi khi tách âm thanh: {e}")

def separate_vocals_and_noise(audio_path):
    print("✂️ Tầng 1: AI Demucs đang tách giọng người và nhạc nền...")
    try:
        subprocess.run(
            ["demucs", "--two-stems=vocals", audio_path], 
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        vocals_path = f"separated/htdemucs/{base_name}/vocals.wav"
        background_path = f"separated/htdemucs/{base_name}/no_vocals.wav"
        return vocals_path, background_path
    except Exception as e:
        print(f"❌ Lỗi khi chạy Demucs: {e}")
        return audio_path, audio_path

def process_video_pipeline(vocals_path, background_path):
    print("🔍 Tầng 2: AI Phân tích Giọng nói đang làm việc...")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=HF_TOKEN)
    
    audio_data, sample_rate = librosa.load(vocals_path, sr=16000)
    waveform = torch.from_numpy(audio_data).unsqueeze(0)
    diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate})

    print("🤖 Đang tải Whisper để bóc băng...")
    model = whisper.load_model("small") 
    result = model.transcribe(vocals_path)
    whisper_segments = result["segments"]

    print("\n🎬 Tầng 3: Bắt đầu quá trình Dịch & Lồng tiếng...")
    try:
        final_audio = AudioSegment.from_wav(background_path)
    except:
        final_audio = AudioSegment.silent(duration=60000)

    VOICE_MAP = {
        "SPEAKER_00": "vi-VN-NamMinhNeural",  
        "SPEAKER_01": "vi-VN-HoaiMyNeural",   
        "Chưa rõ": "vi-VN-NamMinhNeural"      
    }

    print("=" * 70)
    for i, w_seg in enumerate(whisper_segments):
        w_start = w_seg["start"]
        w_end = w_seg["end"]
        text_goc = w_seg["text"].strip()
        
        if not text_goc: continue 
        
        speaker_overlaps = {}
        for turn, _, speaker in diarization.speaker_diarization.itertracks(yield_label=True):
            overlap_start = max(w_start, turn.start)
            overlap_end = min(w_end, turn.end)
            overlap_duration = max(0.0, overlap_end - overlap_start)
            if overlap_duration > 0:
                speaker_overlaps[speaker] = speaker_overlaps.get(speaker, 0) + overlap_duration
        
        speaker_id = max(speaker_overlaps, key=speaker_overlaps.get) if speaker_overlaps else "Chưa rõ"
        
        text_dich = GoogleTranslator(source='auto', target='vi').translate(text_goc)
        
        # Bỏ qua nếu dịch ra rỗng
        if not text_dich or not text_dich.strip():
            continue

        print(f"⏰ [{round(w_start, 1)}s] 👤 {speaker_id}: {text_dich}")
        
        voice_name = VOICE_MAP.get(speaker_id, "vi-VN-NamMinhNeural")
        temp_mp3 = f"temp_{i}.mp3"
        
        # --- CƠ CHẾ CHỐNG SPAM & RETRY ---
        thanh_cong = False
        for attempt in range(3):
            try:
                asyncio.run(generate_tts(text_dich, voice_name, temp_mp3))
                thanh_cong = True
                break
            except Exception as e:
                print(f"   ⚠️ Mạng chập chờn, đang thử lại (Lần {attempt + 1}/3)...")
                time.sleep(2) # Nghỉ 2 giây cho Microsoft "nguội" máy
        
        if not thanh_cong:
            print("   ❌ Bỏ qua câu này vì hệ thống lồng tiếng từ chối.")
            continue
        # --------------------------------
        
        tts_segment = AudioSegment.from_mp3(temp_mp3)
        start_time_ms = int(w_start * 1000)
        final_audio = final_audio.overlay(tts_segment, position=start_time_ms)
        
        os.remove(temp_mp3)
        
        # Nghỉ ngơi 0.5 giây trước khi gọi câu tiếp theo để tránh bị khóa IP
        time.sleep(0.5)

    print("=" * 70)
    output_filename = "FINAL_DUBBED_AUDIO.wav"
    final_audio.export(output_filename, format="wav")
    print(f"🎉 XUẤT THẦN! File lồng tiếng hoàn chỉnh đã được lưu tại: {output_filename}")

if __name__ == "__main__":
    video_file = "test_video.mp4" 
    audio_file = "extracted_audio.wav"

    if os.path.exists(video_file):
        extract_audio(video_file, audio_file)
        vocals_file, background_file = separate_vocals_and_noise(audio_file)
        
        if vocals_file:
            process_video_pipeline(vocals_file, background_file)
    else:
        print(f"⚠️ Không tìm thấy file {video_file}.")
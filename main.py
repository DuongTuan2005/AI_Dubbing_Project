import warnings
warnings.filterwarnings("ignore")

import os
import sys
import time
import math
import torch
import librosa
import whisper
import ffmpeg
import subprocess
from pydub import AudioSegment
from deep_translator import GoogleTranslator
from pyannote.audio import Pipeline

# --- KẾT NỐI OPENVOICE V2 ---
sys.path.append(os.path.join(os.getcwd(), 'OpenVoice-main'))
from openvoice import se_extractor
from openvoice.api import ToneColorConverter

# 🔑 ĐIỀN TOKEN CỦA BẠN VÀO ĐÂY:
HF_TOKEN = "ĐIỀN_TOKEN_CỦA_BẠN_VÀO_ĐÂY"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def generate_base_tts_sync(text, voice, output_path):
    cmd = [sys.executable, "-m", "edge_tts", "--text", text, "--voice", voice, "--write-media", output_path]
    for attempt in range(3):
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                return 
        except Exception:
            pass
        time.sleep(1.5)
    raise Exception("Lỗi kết nối Edge-TTS CLI")

# 🎛️ TẦNG 3: FFmpeg Atempo (Ép thời gian không làm méo giọng)
def apply_atempo(input_path, output_path, speed_factor):
    # FFmpeg atempo giới hạn từ 0.5 đến 100.0
    speed_factor = max(0.5, min(speed_factor, 100.0))
    cmd = [
        "ffmpeg", "-y", "-i", input_path, 
        "-filter:a", f"atempo={speed_factor}", 
        output_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def extract_audio(video_path, audio_path):
    print(f"⏳ Tách âm thanh từ {video_path}...")
    try:
        stream = ffmpeg.input(video_path)
        stream = ffmpeg.output(stream, audio_path, acodec='pcm_s16le', ac=1, ar='16k')
        ffmpeg.run(stream, overwrite_output=True, quiet=True)
    except Exception as e:
        pass

def separate_vocals(audio_path):
    print("✂️ Tầng 1: AI Demucs (Tách giọng & Nhạc)...")
    try:
        subprocess.run(
            ["demucs", "--two-stems=vocals", audio_path], 
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        return f"separated/htdemucs/{base_name}/vocals.wav", f"separated/htdemucs/{base_name}/no_vocals.wav"
    except Exception:
        return audio_path, audio_path

def process_ultimate_pipeline(vocals_path, background_path, original_audio_path):
    print(f"🚀 Kích hoạt Động cơ: {DEVICE.upper()}")
    
    print("🔍 Tầng 2.1: Whisper bóc băng...")
    model = whisper.load_model("medium", device="cpu")
    result = model.transcribe(vocals_path)
    whisper_segments = result["segments"]
    del model
    torch.cuda.empty_cache()

    print("🔍 Tầng 2.2: Pyannote nhận diện nhân vật...")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN)
    pipeline.to(torch.device(DEVICE))
    audio_data, sample_rate = librosa.load(vocals_path, sr=16000)
    waveform = torch.from_numpy(audio_data).unsqueeze(0)
    diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate})
    del pipeline
    torch.cuda.empty_cache()
    
    print("🧠 Tầng 2.3: Nạp hệ thống 'Ve Sầu Thoát Xác' (OpenVoice V2)...")
    ckpt_dir = "OpenVoice-main/checkpoints_v2_0417"
    config_path = os.path.join(ckpt_dir, 'converter', 'config.json')
    converter = ToneColorConverter(config_path, device=DEVICE)
    converter.load_ckpt(os.path.join(ckpt_dir, 'converter', 'checkpoint.pth'))
    
    try:
        final_audio = AudioSegment.from_wav(background_path)
    except:
        final_audio = AudioSegment.silent(duration=60000)
        
    orig_audio_seg = AudioSegment.from_wav(original_audio_path)

    VOICE_MAP = {
        "SPEAKER_00": "vi-VN-NamMinhNeural",  
        "SPEAKER_01": "vi-VN-NamMinhNeural",  
        "SPEAKER_02": "vi-VN-HoaiMyNeural",   
        "Chưa rõ": "vi-VN-NamMinhNeural"
    }

    print("\n🎬 BẮT ĐẦU QUY TRÌNH ĐỒNG BỘ 3 TẦNG (AV SYNC)...")
    print("=" * 70)

    for i, w_seg in enumerate(whisper_segments):
        w_start = w_seg["start"]
        w_end = w_seg["end"]
        target_duration = w_end - w_start  # Thời lượng video gốc cho phép
        
        text_goc = w_seg["text"].strip()
        if not text_goc: continue 
        
        speaker_overlaps = {}
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            overlap_duration = max(0.0, min(w_end, turn.end) - max(w_start, turn.start))
            if overlap_duration > 0:
                speaker_overlaps[speaker] = speaker_overlaps.get(speaker, 0) + overlap_duration
        speaker_id = max(speaker_overlaps, key=speaker_overlaps.get) if speaker_overlaps else "Chưa rõ"
        
        # 🟢 TẦNG 1: Dịch thuật & Rút gọn độ dài AI
        try:
            text_dich = GoogleTranslator(source='auto', target='vi').translate(text_goc)
            time.sleep(0.3)
        except Exception:
            text_dich = text_goc

        if not text_dich or not text_dich.strip(): continue
        
        # Heuristic rút gọn cơ bản: Người Việt đọc ~ 3.5 từ/giây. 
        # Nếu câu dịch dài hơn giới hạn này, ép cắt bớt từ rườm rà (giữ lại ý chính)
        max_words = max(2, int(target_duration * 4.0)) 
        words = text_dich.split()
        if len(words) > max_words:
            text_dich = " ".join(words[:max_words])
            print(f"   ✂️ [Tầng 1] Đã rút gọn kịch bản để khớp với {round(target_duration,1)}s video")

        print(f"⏰ [{round(w_start, 1)}s] 👤 {speaker_id}: {text_dich}")
        
        temp_mp3 = f"temp_base_{i}.mp3"
        temp_base_tts = f"temp_base_{i}.wav"
        temp_target_ref = f"temp_ref_{i}.wav"
        temp_final_out = f"temp_final_{i}.wav"
        temp_synced_out = f"temp_synced_{i}.wav"
        
        # 🟢 TẦNG 2: TTS Sinh Giọng Thô
        voice_name = VOICE_MAP.get(speaker_id, "vi-VN-NamMinhNeural")
        try:
            generate_base_tts_sync(text_dich, voice_name, temp_mp3)
            AudioSegment.from_file(temp_mp3).export(temp_base_tts, format="wav")
        except Exception as e:
            continue
            
        # 🟢 Lồng DNA giọng gốc
        ref_segment = orig_audio_seg[int(w_start * 1000) : int(w_end * 1000)]
        ref_segment.export(temp_target_ref, format="wav")
        
        try:
            source_se, _ = se_extractor.get_se(temp_base_tts, converter, vad=False)
            target_se, _ = se_extractor.get_se(temp_target_ref, converter, vad=False)
            converter.convert(
                audio_src_path=temp_base_tts,
                src_se=source_se,
                tgt_se=target_se,
                output_path=temp_final_out,
                message="@MyShell"
            )
        except Exception:
            # Nếu OpenVoice lỗi, dùng tạm TTS gốc
            AudioSegment.from_wav(temp_base_tts).export(temp_final_out, format="wav")

        # 🟢 TẦNG 3: Ép tốc độ (Atempo) & Ràng buộc thời gian
        audio_to_sync = AudioSegment.from_wav(temp_final_out)
        current_duration = len(audio_to_sync) / 1000.0
        
        # Tính toán tỷ lệ chênh lệch
        speed_ratio = current_duration / target_duration
        
        if speed_ratio > 1.05: # Audio dài hơn video > 5%
            if speed_ratio <= 1.25:
                # Nằm trong ngưỡng an toàn -> Ép tốc độ đọc nhanh lên
                print(f"   ⏩ [Tầng 3] Tăng tốc độ đọc lên {round(speed_ratio,2)}x")
                apply_atempo(temp_final_out, temp_synced_out, speed_ratio)
                synced_segment = AudioSegment.from_wav(temp_synced_out)
            else:
                # Dài lố giới hạn (> 25%) -> Ép tốc độ max 1.25, sau đó CẮT TRIMMING (Freeze Audio)
                print(f"   ⚠️ [Fallback] Ép tốc 1.25x và Trim cứng đuôi để tránh lẹm câu sau")
                apply_atempo(temp_final_out, temp_synced_out, 1.25)
                synced_segment = AudioSegment.from_wav(temp_synced_out)
                # Cắt đi phần thừa
                synced_segment = synced_segment[:int(target_duration * 1000)]
        elif speed_ratio < 0.9: # Audio ngắn hơn video quá nhiều
            # Nối thêm khoảng lặng vào đuôi (Silence Padding) để giữ nhịp
            print(f"   ⏸️ [Fallback] Audio quá ngắn, bù thêm khoảng lặng {round(target_duration - current_duration, 1)}s")
            silence_duration_ms = int((target_duration - current_duration) * 1000)
            synced_segment = audio_to_sync + AudioSegment.silent(duration=silence_duration_ms)
        else:
            # Vừa vặn hoàn hảo
            synced_segment = audio_to_sync

        # Ráp vào trục thời gian tổng
        insert_pos = int(w_start * 1000)
        # Nếu mảng background tổng chưa đủ dài, kéo giãn nó ra bằng khoảng lặng
        if insert_pos + len(synced_segment) > len(final_audio):
            final_audio += AudioSegment.silent(duration=(insert_pos + len(synced_segment) - len(final_audio)))
            
        final_audio = final_audio.overlay(synced_segment, position=insert_pos)
        
        # Dọn rác
        for f in [temp_mp3, temp_base_tts, temp_target_ref, temp_final_out, temp_synced_out]:
            if os.path.exists(f): os.remove(f)

    print("=" * 70)
    output_audio = "FINAL_CLONED_AUDIO.wav"
    final_audio.export(output_audio, format="wav")
    
    print("\n🎞️ Tầng 4: Ghép thành Video Thành Phẩm...")
    output_video = "FINAL_DUBBED_VIDEO.mp4"
    try:
        input_video = ffmpeg.input(video_file)
        input_audio = ffmpeg.input(output_audio)
        out = ffmpeg.output(input_video.video, input_audio.audio, output_video, vcodec='copy', acodec='aac', strict='experimental')
        ffmpeg.run(out, overwrite_output=True, quiet=True)
        print(f"🎉 AV SYNC HOÀN TẤT: Đã lưu file {output_video}")
    except Exception as e:
        print(f"   ⚠️ Lỗi chèn video ({e})")

if __name__ == "__main__":
    video_file = "test_video.mp4" 
    audio_file = "extracted_audio.wav"

    if os.path.exists(video_file):
        extract_audio(video_file, audio_file)
        vocals_file, background_file = separate_vocals(audio_file)
        if vocals_file:
            process_ultimate_pipeline(vocals_file, background_file, audio_file)
    else:
        print(f"⚠️ Không tìm thấy file {video_file}.")
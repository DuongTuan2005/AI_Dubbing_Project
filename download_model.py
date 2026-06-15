from huggingface_hub import snapshot_download
import os

print("🌐 [CÁCH CHẮC CHẮN 100%] Tải thẳng từng file gốc từ kho OpenVoiceV2...")
print("⏳ Bỏ qua file ZIP. Đang hút dữ liệu về máy (khoảng 1.5GB)...")

# Tạo sẵn ổ khóa
os.makedirs("OpenVoice-main/checkpoints_v2_0417", exist_ok=True)

# Tải bản đã giải nén sẵn từ ĐÚNG kho chứa V2 (myshell-ai/OpenVoiceV2)
snapshot_download(
    repo_id="myshell-ai/OpenVoiceV2",
    local_dir="OpenVoice-main/checkpoints_v2_0417"
)

print("✅ ĐÃ XONG! Không cần thao tác kéo thả hay giải nén gì thêm.")
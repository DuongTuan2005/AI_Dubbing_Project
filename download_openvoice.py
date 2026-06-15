import urllib.request
import zipfile
import os

url = "https://github.com/myshell-ai/OpenVoice/archive/refs/heads/main.zip"
file_name = "OpenVoice-main.zip"

print("🌐 Đang tải mã nguồn OpenVoice...")
urllib.request.urlretrieve(url, file_name)

print("📦 Đang giải nén mã nguồn...")
with zipfile.ZipFile(file_name, 'r') as zip_ref:
    zip_ref.extractall(".")

print("✅ Đã giải nén thành công thư mục 'OpenVoice-main'!")
"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/5 16:44
@Desc    : 
@Version : 1.0
"""

import requests
import time
import json
import zipfile
import io
import os
from dotenv import load_dotenv
load_dotenv(override=True)

token = os.getenv("MINERU_TOKEN")
file_path = r"D:\ai2026\code\rag_langchain_code\code_1205\data\10华夏收入混合型证券投资基金2024年年度报告.pdf"
file_name = os.path.basename(file_path)

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {token}"
}

# 1. 申请预签名上传 URL (Apply for a presigned upload URL)
apply_url = "https://mineru.net/api/v4/file-urls/batch"
apply_data = {
    "model_version": "vlm",
    "files": [
        {"name": file_name, "data_id": "file_001"}
    ]
}

print("正在申请上传凭证...")
res = requests.post(apply_url, headers=headers, json=apply_data)
res_data = res.json()
print("Upload URL Response:", res_data)

# ---------------- 修复点 1 ----------------
# 根据实际返回的 JSON 结构提取 batch_id 和 upload_url
batch_id = res_data["data"]["batch_id"]
# 注意：API 返回的是 file_urls 列表，直接取第 0 个元素即可
upload_url = res_data["data"]["file_urls"][0]
# ------------------------------------------

# 2. 通过 PUT 请求上传本地文件到 OSS
print("正在上传文件...")
with open(file_path, "rb") as f:
    # 请求预签名 URL 时，不需要带上 MinerU 的身份验证 header
    put_res = requests.put(upload_url, data=f)
    print("Upload Status:", put_res.status_code)

if put_res.status_code != 200:
    print("文件上传失败，请检查网络或 URL。")
    exit()

# 3. 轮询获取解析结果，并保存到本地
results_url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"

print("文件上传成功，开始轮询解析结果（大模型解析可能需要几分钟，请耐心等待）...")
max_retries = 60  # 增加最大轮询次数，PDF越长越慢
retry_interval = 5  # 每次轮询间隔 5 秒

save_path = os.path.join(os.path.dirname(file_path), f"{file_name}_extract_result.json")

for attempt in range(max_retries):
    results_res = requests.get(results_url, headers=headers)
    result_data = results_res.json()

    # 安全地获取当前文件的状态
    try:
        current_file_info = result_data["data"]["extract_result"][0]
        state = current_file_info.get("state", "unknown")
    except (KeyError, IndexError, TypeError):
        state = "unknown"

    print(f"[第 {attempt + 1} 次尝试] 当前状态: {state}")

    # 状态机判断
    if state == "done":
        # 1. 保存 JSON 结果 (你原有的逻辑)
        with open(save_path, "w", encoding="utf-8") as json_file:
            json.dump(result_data, json_file, ensure_ascii=False, indent=4)
        print(f"🎉 解析彻底完成！JSON 元数据已保存至: {save_path}")

        # 2. 提取 ZIP 下载链接
        zip_url = current_file_info.get("full_zip_url")

        if zip_url:
            print(f"📦 发现结果压缩包，准备下载: {zip_url}")

            # 3. 创建一个同名的文件夹用来存放解压后的文件
            extract_folder = os.path.join(os.path.dirname(file_path), f"{file_name}_extracted")
            os.makedirs(extract_folder, exist_ok=True)

            # 4. 下载并直接在内存中解压
            print(f"⏳ 正在下载并解压，请稍候...")

            download_headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }

            # 💡 修复点 2：加入下载重试机制，应对 SSL EOF 错误
            max_dl_retries = 3
            for dl_attempt in range(max_dl_retries):
                try:
                    # 加入 timeout 防止死等
                    zip_response = requests.get(zip_url, headers=download_headers, timeout=60)

                    if zip_response.status_code == 200:
                        with zipfile.ZipFile(io.BytesIO(zip_response.content)) as z:
                            z.extractall(extract_folder)
                        print(f"✅ 下载并解压成功！所有文件已提取至: {extract_folder}")
                        break  # 成功则跳出重试循环
                    else:
                        print(f"❌ ZIP 包下载失败，HTTP 状态码: {zip_response.status_code}")
                        break  # 状态码不对说明不是网络闪断，直接跳出

                except requests.exceptions.SSLError as e:
                    print(f"⚠️ 第 {dl_attempt + 1} 次下载遇到 SSL/网络错误: {e}")
                    if dl_attempt < max_dl_retries - 1:
                        print("两秒后重新尝试下载...")
                        time.sleep(2)
                    else:
                        print(f"❌ 下载多次失败。你可以手动复制下方链接到浏览器中下载：\n{zip_url}")

        break  # 结束轮询循环

    # 如果是 waiting-file 或 processing，继续等待
    print(f"解析中，等待 {retry_interval} 秒后重试...")
    time.sleep(retry_interval)
else:
    print(f"超时！达到了最大尝试次数（{max_retries}次），请稍后再手动查询。")

"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/5 16:44
@Desc    : 
@Version : 1.0
"""

import requests
import os
from dotenv import load_dotenv
load_dotenv(override=True)

token = os.getenv("MINERU_TOKEN")
batch_id = "d4b8ca5a-be30-4fd9-94d9-4a25adcd30a2"
url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"
header = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {token}"
}

res = requests.get(url, headers=header)
print(res.status_code)
print(res.json())
print(res.json()["data"])

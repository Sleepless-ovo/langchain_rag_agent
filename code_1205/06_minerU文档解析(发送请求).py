"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/5 16:43
@Desc    : 
@Version : 1.0
"""

import requests
import os
from dotenv import load_dotenv
load_dotenv(override=True)

token = os.getenv("MINERU_TOKEN")
url = "https://mineru.net/api/v4/file-urls/batch"
header = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {token}"
}
file_path = ["data/10华夏收入混合型证券投资基金2024年年度报告.pdf"]

data = {
    "files": [
        {"name":os.path.abspath(name), "data_id": str(id)} for id,name in enumerate(file_path)
    ],
    "model_version":"vlm"
}

try:
    response = requests.post(url,headers=header,json=data)
    if response.status_code == 200:
        result = response.json()
        print('response success. result:{}'.format(result))
        if result["code"] == 0:
            batch_id = result["data"]["batch_id"]
            urls = result["data"]["file_urls"]
            print('batch_id:{},urls:{}'.format(batch_id, urls))
            for i in range(0, len(urls)):
                with open(file_path[i], 'rb') as f:
                    res_upload = requests.put(urls[i], data=f)
                    if res_upload.status_code == 200:
                        print(f"{urls[i]} upload success")
                    else:
                        print(f"{urls[i]} upload failed")
        else:
            print('apply upload url failed,reason:{}'.format(result["msg"]))
    else:
        print('response not success. status:{} ,result:{}'.format(response.status_code, response))
except Exception as err:
    print(err)

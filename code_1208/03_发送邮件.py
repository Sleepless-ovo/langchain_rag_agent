"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/8 14:08
@Desc    : 
@Version : 1.0
"""

from email.utils import formataddr
from email.mime.text import MIMEText
import smtplib
import os
from dotenv import load_dotenv
load_dotenv(override=True)

from_addr = "1991131946@qq.com"
smtp_password = os.getenv("EMAIL_SMTP")
# smtp服务器
smtp_server = "smtp.qq.com"
to_address = ["1478980931@qq.com"]
from_name = "Jsl"

# 信件内容
msg = MIMEText("你好，很高心见到你","plain","utf-8")
msg["Subject"] = "打招呼"
msg["From"] = formataddr([from_name,from_addr])
msg["To"] = ", ".join(to_address)

try:
    # 发送邮件
    # 1.连接服务器
    server = smtplib.SMTP_SSL(smtp_server.encode(),port=465)
    # 2.登录服务器
    server.login(from_addr,smtp_password)
    # 3.发送邮件
    server.sendmail(from_addr,to_address,msg.as_string())

    print("邮件发送成功")
except:
    print("邮件发送失败")
finally:
    server.close()  # 关闭服务器连接








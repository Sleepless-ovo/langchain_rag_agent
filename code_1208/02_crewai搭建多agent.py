"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/8 11:12
@Desc    : 
@Version : 1.0
"""

from email.utils import formataddr
from email.mime.text import MIMEText
import smtplib
import os,traceback
from dotenv import load_dotenv
load_dotenv(override=True)
from crewai import Crew,Agent,Task,Process,LLM
from crewai.tools import tool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
@tool
def save_email_to_local(email_content: str) -> str:
    """保存书信到本地
    :param email_content: 书信内容
    :return: 保存成功或失败
    """
    try:
        file_path = os.path.join(BASE_DIR, "email_content.txt")
        with open(file_path, 'w', encoding='utf-8') as fp:
            fp.write(email_content)
        return "书信保存成功"
    except Exception as e:
        return f"书信保存失败: {e}"

@tool
def send_email(to_email_add: str) -> str:
    """读取 email_content.txt 并发送邮件。
    :param to_email_add: 收信人邮箱
    """
    print(f"[send_email] called with to={to_email_add}")
    from_name = "Jsl"
    from_addr = "1991131946@qq.com"
    smtp_password = os.getenv("EMAIL_SMTP")
    smtp_server = "smtp.qq.com"

    if not smtp_password:
        return "邮件发送失败: EMAIL_SMTP 环境变量未设置"

    file_path = os.path.join(BASE_DIR, "email_content.txt")
    try:
        with open(file_path, "r", encoding="utf-8") as fp:
            content = fp.read()
    except FileNotFoundError:
        return f"邮件发送失败: 文件不存在 {file_path}"

    msg = MIMEText(content, "plain", "utf-8")
    msg["Subject"] = "信件"
    msg["From"] = formataddr((from_name, from_addr))
    msg["To"] = to_email_add

    server = None
    try:
        server = smtplib.SMTP_SSL(smtp_server, 465, timeout=10)
        server.login(from_addr, smtp_password)
        server.sendmail(from_addr, [to_email_add], msg.as_string())
        return "邮件发送成功"
    except Exception as e:
        traceback.print_exc()
        return f"邮件发送失败: {e}"
    finally:
        if server is not None:
            try:
                server.close()
            except Exception:
                pass

llm = LLM(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    context_window_size=524288
)

# 单个智能体搭建
write_agent = Agent(
    llm=llm,
    role="作家",
    goal="根据用户需求，创作情感丰富的文章(不超过300个字)",
    backstory="你是一名优秀的作家，擅长创作情感丰富的文章，文章内容必须符合中文语法。",
    tools=[],
    verbose=True
)
edit_agent = Agent(
    llm=llm,
    role="内容编辑",
    goal="根据作家创作内容，进行编辑和优化",
    backstory="你是一名优秀的内容编辑师，在书信编写方面有丰富的经验，需要将作家创作的内容，整理成书信的格式，并将书信保存到本地。",
    tools=[save_email_to_local],
    verbose=True
)
send_agent = Agent(
    llm=llm,
    role="寄信人",
    goal="将编辑好的书信以邮件的形式发送给指定的人",
    backstory="你是一名勤恳的信使，专注于书信传递，必须使用工具将书信发送给指定的人，如果成功，记得回复:'信件已成功发送'；如果失败，回复:'发送失败'。",
    tools=[send_email],
    verbose=True
)

# 任务
write_task = Task(
    description="根据用户需求{content},创作情感丰富的文章。最后的输出结果中必须包含情感表示",
    agent=write_agent,
    expected_output=""
)
edit_task = Task(
    description="检查语法错误并修正，将内容调整成书信格式",
    agent=edit_agent,
    expected_output=""
)
send_task = Task(
    description="根据用户需求{content}，将保存到本地的书信，发送给指定的人",
    agent=send_agent,
    expected_output="信件已发送成功或信件发送失败"
)

# 搭建多智能体
team = Crew(
    agents=[write_agent,edit_agent,send_agent],
    tasks=[write_task,edit_task,send_task],
    process=Process.sequential,  # 方式1：顺序完成

    # process=Process.hierarchical,  # 方式2：大模型指定agent执行
    # manager_llm=llm,  # 指定哪个agent执行任务的模型，这里使用大模型
    # planning=True,
    # planning_llm=llm,  # 计划大模型，这里使用大模型
)

# 运行任务
input_text = input("请输入你的内容: ")
result = team.kickoff(inputs={"content":input_text})
print(result)







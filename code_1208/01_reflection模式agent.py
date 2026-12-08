"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/8 09:32
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI


class ReflectAgent:
    def __init__(self):
        # 生成模型
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL_NAME"),
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
            extra_body={"thinking": {"type": "disabled"}}
        )
        # 评估模型
        self.judge = ChatOpenAI(
            model=os.getenv("JUDGE_MODEL_NAME"),
            api_key=os.getenv("JUDGE_API_KEY"),
            base_url=os.getenv("JUDGE_BASE_URL"),
            extra_body={"thinking": {"type": "disabled"}}
        )

    def generate(self, theme:str) -> str:
        prompt=f"""
        你是一个写作高手，根据用户的主题，写出高质量的文章(800字左右)。
        用户主题：{theme}
        直接写出文章。
        """
        result = self.llm.invoke(prompt)
        return result.content

    def reflect(self, theme:str, article:str) -> tuple[str,str]:
        judge_prompt=f"""
        你是评估专家，根据用户的主题和当前的文章，进行评判性评估。
        用户主题：{theme}
        当前文章：{article}
        请根据以上信息，进行批判性评估：
         1.找出存在的问题(逻辑错误、语法错误、内容错误、表述不清等)
         2.提出具体的改进建议
         3.给出质量分数(0-10分)
        格式：
            问题：
            建议：
            评分：X/10
        """
        result = self.judge.invoke(judge_prompt)
        score = result.content.split("评分：")[1].split("/")[0]
        return result.content, score

    def improve(self, theme:str, article:str, judge_result:str) -> str:
        improve_prompt=f"""
        你是优化专家，根据用户主题、当前文章及改进建议，对当前文章进行优化。
        用户主题：{theme}
        当前文章：{article}
        改进建议：{judge_result}
        根据上面的改进建议，优化当前文章。
        优化后的内容：
        """
        result = self.llm.invoke(improve_prompt)
        return result.content

    def run(self, theme:str):
        article = self.generate(theme)
        print(f"初始文章：{article}")
        count = 0
        while True:
            judge_result, score = self.reflect(theme, article)
            print(f"第{count}次评估：{judge_result}")
            print(f"第{count}次评估评分：{score}")

            if float(score) >= 9.5 or count >= 3:
                return article

            article = self.improve(theme, article, judge_result)
            print("---------------------")
            print(f"第{count}次优化后的文章：{article}")
            count += 1

if __name__ == "__main__":
    agent = ReflectAgent()
    while True:
        input_text = input("请输入文章主题: ")
        if input_text == "退出":
            break
        article = agent.run(input_text)
        print("---------------------")

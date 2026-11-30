"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/30 10:02
@Desc    : 
@Version : 1.0
"""

import ragas

print(ragas.__version__)

from ragas.metrics import (
    ContextPrecision,
    ContextRecall,

    Faithfulness,
    ResponseRelevancy,

    AnswerCorrectness
)






